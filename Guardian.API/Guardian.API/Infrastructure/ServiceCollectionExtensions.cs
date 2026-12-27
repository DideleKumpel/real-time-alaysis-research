using System.Text.Json.Serialization;
using Guardian.API.Data;
using Guardian.API.Infrastructure.Auth;
using Guardian.API.Infrastructure.Email;
using Guardian.API.Infrastructure.Errors;
using Guardian.API.Infrastructure.OpenApi;
using Guardian.API.Infrastructure.Options;
using Guardian.API.Infrastructure.Push;
using System.Threading.RateLimiting;
using Guardian.API.Infrastructure.Storage;
using Guardian.API.Models.Entities;
using Guardian.API.Repositories;
using Guardian.API.Services;
using Microsoft.AspNetCore.Authentication;
using Microsoft.AspNetCore.Authentication.JwtBearer;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Identity;
using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.Mvc.Formatters;
using Microsoft.AspNetCore.Mvc.Infrastructure;
using Microsoft.AspNetCore.Mvc.ModelBinding.Metadata;
using Microsoft.Extensions.Options;
using Microsoft.IdentityModel.Tokens;

namespace Guardian.API.Infrastructure;

public static class ServiceCollectionExtensions
{
    public static IServiceCollection AddGuardianApi(this IServiceCollection services, IConfiguration configuration)
    {
        services.AddOptions<JwtOptions>().Bind(configuration.GetSection(JwtOptions.Section)).ValidateDataAnnotations().ValidateOnStart();
        services.AddOptions<StorageOptions>().Bind(configuration.GetSection(StorageOptions.Section)).ValidateDataAnnotations().ValidateOnStart();
        services.AddOptions<RateLimitOptions>().Bind(configuration.GetSection(RateLimitOptions.Section)).ValidateDataAnnotations().ValidateOnStart();
        services.AddOptions<PushOptions>().Bind(configuration.GetSection(PushOptions.Section)).ValidateDataAnnotations().ValidateOnStart();
        services.AddOptions<EmailOptions>().Bind(configuration.GetSection(EmailOptions.Section)).ValidateDataAnnotations().ValidateOnStart();

        services.AddSingleton(TimeProvider.System);
        services.AddHttpContextAccessor();

        AddWeb(services);
        AddAuth(services);
        AddRateLimiting(services);
        AddPush(services, configuration);
        AddEmail(services, configuration);
        AddApplication(services);

        services.AddOpenApi(options =>
        {
            options.AddDocumentTransformer<SecuritySchemesTransformer>();
            options.AddOperationTransformer<SecurityRequirementTransformer>();
        });
        services.AddHealthChecks().AddDbContextCheck<GuardianDbContext>();
        return services;
    }

    private static void AddWeb(IServiceCollection services)
    {
        var enumConverter = new JsonStringEnumConverter(allowIntegerValues: false);
        services.AddControllers(options =>
            {
                // null w odpowiedzi to 200 z "null" (np. brak ustawień stacji), a nie 204.
                options.OutputFormatters.RemoveType<HttpNoContentOutputFormatter>();
                // Klucze błędów walidacji jako nazwy pól JSON (camelCase).
                options.ModelMetadataDetailsProviders.Add(new SystemTextJsonValidationMetadataProvider());
            })
            .AddJsonOptions(o => o.JsonSerializerOptions.Converters.Add(enumConverter))
            .ConfigureApiBehaviorOptions(o => o.InvalidModelStateResponseFactory = context =>
            {
                var factory = context.HttpContext.RequestServices.GetRequiredService<ProblemDetailsFactory>();
                var problem = factory.CreateValidationProblemDetails(context.HttpContext, context.ModelState,
                    StatusCodes.Status400BadRequest, "Niepoprawne dane.");
                return new BadRequestObjectResult(problem) { ContentTypes = { "application/problem+json" } };
            });
        services.ConfigureHttpJsonOptions(o => o.SerializerOptions.Converters.Add(enumConverter));

        services.AddProblemDetails(options => options.CustomizeProblemDetails = context =>
        {
            var status = context.ProblemDetails.Status ?? context.HttpContext.Response.StatusCode;
            context.ProblemDetails.Extensions.TryAdd("code", ApiExceptionHandler.DefaultCode(status));
        });
        services.AddExceptionHandler<ApiExceptionHandler>();
    }

    private static void AddAuth(IServiceCollection services)
    {
        services.AddAuthentication(JwtBearerDefaults.AuthenticationScheme)
            .AddJwtBearer()
            .AddScheme<AuthenticationSchemeOptions, DeviceKeyAuthenticationHandler>(AuthConstants.DeviceScheme, null);

        services.AddOptions<JwtBearerOptions>(JwtBearerDefaults.AuthenticationScheme)
            .Configure<IOptions<JwtOptions>>((options, jwtOptions) =>
            {
                var jwt = jwtOptions.Value;
                options.MapInboundClaims = false;
                options.TokenValidationParameters = new TokenValidationParameters
                {
                    ValidIssuer = jwt.Issuer,
                    ValidAudience = jwt.Audience,
                    IssuerSigningKey = TokenService.SigningKey(jwt),
                    NameClaimType = AuthConstants.UserIdClaim,
                    ClockSkew = TimeSpan.FromSeconds(30),
                };
            });

        services.AddAuthorization(options =>
        {
            // [Authorize] = użytkownik z JWT; stacja z kluczem dostaje tu 401.
            options.DefaultPolicy = new AuthorizationPolicyBuilder(JwtBearerDefaults.AuthenticationScheme)
                .RequireAuthenticatedUser()
                .RequireClaim(AuthConstants.UserIdClaim)
                .Build();
            // Endpointy /devices/me/* — tylko klucz stacji; użytkownik z JWT dostaje 401.
            options.AddPolicy(AuthConstants.DevicePolicy, new AuthorizationPolicyBuilder(AuthConstants.DeviceScheme)
                .RequireAuthenticatedUser()
                .RequireClaim(AuthConstants.DeviceIdClaim)
                .Build());
        });

        services.AddSingleton<TokenService>();
        services.AddScoped<IPasswordHasher<User>, PasswordHasher<User>>();
    }

    private const int AuthWindowSegments = 6;

    /// <summary>Limit prób logowania/rejestracji/odświeżania/dołączania kodem na adres IP (okno przesuwne).</summary>
    private static void AddRateLimiting(IServiceCollection services)
    {
        services.AddRateLimiter(options =>
        {
            options.AddPolicy(RateLimitOptions.AuthPolicy, context =>
            {
                var limits = context.RequestServices.GetRequiredService<IOptions<RateLimitOptions>>().Value;
                var ip = context.Connection.RemoteIpAddress?.ToString() ?? "unknown";
                return RateLimitPartition.GetSlidingWindowLimiter(ip, _ => new SlidingWindowRateLimiterOptions
                {
                    PermitLimit = limits.AuthPermitLimit,
                    Window = TimeSpan.FromSeconds(limits.AuthWindowSeconds),
                    SegmentsPerWindow = AuthWindowSegments,
                    QueueLimit = 0,
                });
            });
            options.OnRejected = async (context, ct) =>
            {
                var http = context.HttpContext;
                http.Response.StatusCode = StatusCodes.Status429TooManyRequests;
                // Okno przesuwne nie podaje czasu w metadanych — wtedy najbliższe zwolnienie to koniec segmentu okna.
                var limits = http.RequestServices.GetRequiredService<IOptions<RateLimitOptions>>().Value;
                var retryAfter = context.Lease.TryGetMetadata(MetadataName.RetryAfter, out var fromLease)
                    ? fromLease
                    : TimeSpan.FromSeconds((double)limits.AuthWindowSeconds / AuthWindowSegments);
                http.Response.Headers.RetryAfter = ((int)Math.Ceiling(retryAfter.TotalSeconds)).ToString();
                var problem = new ProblemDetails
                {
                    Status = StatusCodes.Status429TooManyRequests,
                    Title = "Zbyt wiele prób — spróbuj ponownie za chwilę.",
                };
                problem.Extensions["code"] = "too_many_requests";
                await http.RequestServices.GetRequiredService<IProblemDetailsService>()
                    .WriteAsync(new ProblemDetailsContext { HttpContext = http, ProblemDetails = problem });
            };
        });
    }

    /// <summary>
    /// FCM, gdy Push:Enabled i istnieje plik klucza Push:CredentialsPath; w przeciwnym razie powiadomienia
    /// trafiają tylko do logu (brak pliku przy włączonym push nie blokuje startu API — patrz ostrzeżenie w logu).
    /// </summary>
    private static void AddPush(IServiceCollection services, IConfiguration configuration)
    {
        var contentRoot = configuration[HostDefaults.ContentRootKey] ?? Directory.GetCurrentDirectory();
        services.PostConfigure<PushOptions>(o => o.CredentialsPath = PushOptions.ResolveCredentialsPath(o.CredentialsPath, contentRoot));

        services.AddSingleton<PushQueue>();
        services.AddHostedService<PushDispatcher>();

        var push = new PushOptions();
        configuration.GetSection(PushOptions.Section).Bind(push);
        push.CredentialsPath = PushOptions.ResolveCredentialsPath(push.CredentialsPath, contentRoot);
        if (push.CanUseFcm)
            services.AddSingleton<IPushSender, FcmPushSender>();
        else
            services.AddSingleton<IPushSender, LoggingPushSender>();
    }

    /// <summary>SMTP, gdy Email:Delivery = Smtp; w przeciwnym razie pliki .eml w Email:PickupDirectory.</summary>
    private static void AddEmail(IServiceCollection services, IConfiguration configuration)
    {
        var delivery = configuration.GetValue<string>($"{EmailOptions.Section}:{nameof(EmailOptions.Delivery)}");
        if (string.Equals(delivery, "Smtp", StringComparison.OrdinalIgnoreCase))
            services.AddSingleton<IEmailSender, SmtpEmailSender>();
        else
            services.AddSingleton<IEmailSender, PickupEmailSender>();
    }

    private static void AddApplication(IServiceCollection services)
    {
        services.AddSingleton<IFileStorage, LocalFileStorage>();
        services.AddSingleton<FileUrlSigner>();
        services.AddSingleton<IIncidentNotifier, PushIncidentNotifier>();

        services.AddScoped<UnitOfWork>();
        services.AddScoped<UserRepository>();
        services.AddScoped<RefreshTokenRepository>();
        services.AddScoped<AccountTokenRepository>();
        services.AddScoped<FamilyRepository>();
        services.AddScoped<FamilyMemberRepository>();
        services.AddScoped<InvitationRepository>();
        services.AddScoped<DeviceRepository>();
        services.AddScoped<CameraRepository>();
        services.AddScoped<FaceIdentityRepository>();
        services.AddScoped<FaceSampleRepository>();
        services.AddScoped<FaceEmbeddingRepository>();
        services.AddScoped<StoredFileRepository>();
        services.AddScoped<IncidentRepository>();
        services.AddScoped<PushTokenRepository>();

        services.AddScoped<AuthService>();
        services.AddScoped<UserService>();
        services.AddScoped<AccountEmailService>();
        services.AddScoped<FamilyAccessService>();
        services.AddScoped<FamilyService>();
        services.AddScoped<MemberService>();
        services.AddScoped<InvitationService>();
        services.AddScoped<DeviceService>();
        services.AddScoped<CameraService>();
        services.AddScoped<FaceIdentityService>();
        services.AddScoped<FaceSampleService>();
        services.AddScoped<FaceSyncService>();
        services.AddScoped<IncidentService>();
        services.AddScoped<FileService>();
        services.AddScoped<MyFaceService>();
        services.AddScoped<PushTokenService>();
        services.AddScoped<AccountDeletionService>();
    }
}
