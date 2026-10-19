namespace Guardian.API.Infrastructure.Errors;

/// <summary>Błąd domenowy zamieniany przez <see cref="ApiExceptionHandler"/> na ProblemDetails z polem <c>code</c>.</summary>
public class ApiException(int status, string code, string message) : Exception(message)
{
    public int Status { get; } = status;
    public string Code { get; } = code;
}

public sealed class NotFoundException(string message = "Nie znaleziono zasobu.")
    : ApiException(StatusCodes.Status404NotFound, "not_found", message);

public sealed class UnauthorizedException(string code, string message)
    : ApiException(StatusCodes.Status401Unauthorized, code, message);

public sealed class ForbiddenException(string code = "insufficient_role", string message = "Brak uprawnień do tej operacji.")
    : ApiException(StatusCodes.Status403Forbidden, code, message);

public sealed class ConflictException(string code, string message)
    : ApiException(StatusCodes.Status409Conflict, code, message);

public sealed class GoneException(string code, string message)
    : ApiException(StatusCodes.Status410Gone, code, message);

public sealed class PayloadTooLargeException(string message = "Plik przekracza dozwolony rozmiar.")
    : ApiException(StatusCodes.Status413PayloadTooLarge, "file_too_large", message);

public sealed class UnsupportedMediaTypeException(string message = "Niedozwolony typ pliku.")
    : ApiException(StatusCodes.Status415UnsupportedMediaType, "unsupported_media_type", message);

public sealed class ValidationException(IDictionary<string, string[]> errors)
    : ApiException(StatusCodes.Status400BadRequest, "validation_failed", "Niepoprawne dane.")
{
    public ValidationException(string field, string message)
        : this(new Dictionary<string, string[]> { [field] = [message] }) { }

    public IDictionary<string, string[]> Errors { get; } = errors;
}
