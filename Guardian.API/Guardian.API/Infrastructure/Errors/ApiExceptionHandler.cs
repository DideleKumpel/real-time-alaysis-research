using Microsoft.AspNetCore.Diagnostics;
using Microsoft.AspNetCore.Mvc;

namespace Guardian.API.Infrastructure.Errors;

/// <summary>Zamienia wyjątki na ProblemDetails. Szczegóły nieoczekiwanych błędów trafiają tylko do logu.</summary>
public sealed class ApiExceptionHandler(IProblemDetailsService problems, ILogger<ApiExceptionHandler> logger) : IExceptionHandler
{
    public async ValueTask<bool> TryHandleAsync(HttpContext context, Exception exception, CancellationToken ct)
    {
        ProblemDetails problem;
        switch (exception)
        {
            case ValidationException v:
                problem = new HttpValidationProblemDetails(v.Errors) { Status = v.Status, Title = v.Message };
                problem.Extensions["code"] = v.Code;
                break;
            case ApiException a:
                problem = new ProblemDetails { Status = a.Status, Title = a.Message };
                problem.Extensions["code"] = a.Code;
                break;
            case BadHttpRequestException b:
                // np. przekroczony limit rozmiaru żądania w Kestrel
                problem = new ProblemDetails { Status = b.StatusCode, Title = b.Message };
                problem.Extensions["code"] = b.StatusCode == StatusCodes.Status413PayloadTooLarge ? "file_too_large" : "bad_request";
                break;
            default:
                logger.LogError(exception, "Nieobsłużony wyjątek dla {Method} {Path}", context.Request.Method, context.Request.Path);
                problem = new ProblemDetails { Status = StatusCodes.Status500InternalServerError, Title = "Wystąpił błąd serwera." };
                problem.Extensions["code"] = "internal_error";
                break;
        }

        if (context.Response.HasStarted)
            return false;

        context.Response.StatusCode = problem.Status!.Value;
        return await problems.TryWriteAsync(new ProblemDetailsContext
        {
            HttpContext = context,
            ProblemDetails = problem,
            Exception = exception,
        });
    }

    /// <summary>Kod błędu dla odpowiedzi bez treści (np. 401 z uwierzytelniania, 404 nieznanej ścieżki).</summary>
    public static string DefaultCode(int status) => status switch
    {
        StatusCodes.Status400BadRequest => "validation_failed",
        StatusCodes.Status401Unauthorized => "unauthorized",
        StatusCodes.Status403Forbidden => "forbidden",
        StatusCodes.Status404NotFound => "not_found",
        StatusCodes.Status405MethodNotAllowed => "method_not_allowed",
        StatusCodes.Status413PayloadTooLarge => "file_too_large",
        StatusCodes.Status415UnsupportedMediaType => "unsupported_media_type",
        StatusCodes.Status429TooManyRequests => "too_many_requests",
        _ => "error",
    };
}
