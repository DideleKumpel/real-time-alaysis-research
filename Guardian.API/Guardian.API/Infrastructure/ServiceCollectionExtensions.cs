using System.Text.Json.Serialization;
using Guardian.API.Data;
using Guardian.API.Infrastructure.Auth;
using Guardian.API.Infrastructure.Errors;
using Guardian.API.Infrastructure.OpenApi;
using Guardian.API.Infrastructure.Options;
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

        services.AddSingleton(TimeProvider.System);
        services.AddHttpContextAccessor();

        AddWeb(services);
        AddAuth(services);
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

    private static void AddApplication(IServiceCollection services)
    {
        services.AddSingleton<IFileStorage, LocalFileStorage>();
        services.AddSingleton<FileUrlSigner>();
        services.AddSingleton<IIncidentNotifier, LoggingIncidentNotifier>();

        services.AddScoped<UnitOfWork>();
        services.AddScoped<UserRepository>();
        services.AddScoped<RefreshTokenRepository>();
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

        services.AddScoped<AuthService>();
        services.AddScoped<UserService>();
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
    }
}
