using Guardian.API.Infrastructure.Auth;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.OpenApi;
using Microsoft.OpenApi;

namespace Guardian.API.Infrastructure.OpenApi;

/// <summary>Opis schematów zabezpieczeń: JWT użytkownika i klucz stacji.</summary>
public sealed class SecuritySchemesTransformer : IOpenApiDocumentTransformer
{
    public const string BearerScheme = "Bearer";

    public Task TransformAsync(OpenApiDocument document, OpenApiDocumentTransformerContext context, CancellationToken ct)
    {
        document.Info.Title = "Guardian API";
        document.Info.Description = "API systemu Guardian: konta, rodziny, stacje Guardian.Desktop, twarze i incydenty.";
        document.Components ??= new OpenApiComponents();
        document.Components.SecuritySchemes ??= new Dictionary<string, IOpenApiSecurityScheme>();
        document.Components.SecuritySchemes[BearerScheme] = new OpenApiSecurityScheme
        {
            Type = SecuritySchemeType.Http,
            Scheme = "bearer",
            BearerFormat = "JWT",
            Description = "Access token z POST /api/v1/auth/login (ważny 15 min).",
        };
        document.Components.SecuritySchemes[AuthConstants.DeviceScheme] = new OpenApiSecurityScheme
        {
            Type = SecuritySchemeType.ApiKey,
            In = ParameterLocation.Header,
            Name = AuthConstants.DeviceKeyHeader,
            Description = "Klucz stacji (gdk_...) z parowania POST /api/v1/families/{id}/devices.",
        };
        return Task.CompletedTask;
    }
}

/// <summary>Przypisuje każdemu endpointowi właściwy schemat zabezpieczeń na podstawie [Authorize].</summary>
public sealed class SecurityRequirementTransformer : IOpenApiOperationTransformer
{
    public Task TransformAsync(OpenApiOperation operation, OpenApiOperationTransformerContext context, CancellationToken ct)
    {
        var metadata = context.Description.ActionDescriptor.EndpointMetadata;
        if (metadata.OfType<IAllowAnonymous>().Any())
            return Task.CompletedTask;
        var authorize = metadata.OfType<IAuthorizeData>().ToList();
        if (authorize.Count == 0)
            return Task.CompletedTask;

        var scheme = authorize.Any(a => a.Policy == AuthConstants.DevicePolicy)
            ? AuthConstants.DeviceScheme
            : SecuritySchemesTransformer.BearerScheme;
        operation.Security ??= [];
        operation.Security.Add(new OpenApiSecurityRequirement
        {
            [new OpenApiSecuritySchemeReference(scheme, context.Document)] = [],
        });
        return Task.CompletedTask;
    }
}
