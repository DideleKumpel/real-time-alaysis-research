using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Guardian.APP.Core.Api;

/// <summary>Adres serwera wybierany w aplikacji (emulator, telefon w sieci domowej, serwer publiczny).</summary>
public interface IServerSettings
{
    string BaseUrl { get; set; }
}

/// <summary>Wspólne wysyłanie żądań: budowa adresu, JSON, zamiana odpowiedzi na wyjątki.</summary>
public static class ApiHttp
{
    public const string ApiPrefix = "/api/v1";

    public static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web)
    {
        Converters = { new JsonStringEnumConverter() },
    };

    public static Uri BuildUri(IServerSettings settings, string path, bool api = true) =>
        new($"{settings.BaseUrl.TrimEnd('/')}{(api ? ApiPrefix : "")}{path}");

    public static HttpRequestMessage Request(HttpMethod method, Uri uri, object? body = null) => new(method, uri)
    {
        Content = body is null ? null : JsonContent.Create(body, body.GetType(), options: Json),
    };

    /// <summary>Brak połączenia / timeout / 5xx → <see cref="ApiUnavailableException"/>; 4xx → <see cref="ApiException"/>.</summary>
    public static async Task<HttpResponseMessage> SendAsync(HttpClient http, HttpRequestMessage request, CancellationToken ct)
    {
        HttpResponseMessage response;
        try
        {
            response = await http.SendAsync(request, ct);
        }
        catch (HttpRequestException ex)
        {
            throw new ApiUnavailableException(ex.Message, ex);
        }
        catch (TaskCanceledException ex) when (!ct.IsCancellationRequested)
        {
            throw new ApiUnavailableException("Przekroczono czas oczekiwania na serwer.", ex);
        }

        if ((int)response.StatusCode >= 500)
            throw new ApiUnavailableException($"Serwer zwrócił {(int)response.StatusCode}.");
        if ((int)response.StatusCode is >= 300 and < 400 && response.StatusCode != System.Net.HttpStatusCode.NotModified)
            throw new ApiException((int)response.StatusCode, "redirect",
                $"Serwer przekierowuje na {response.Headers.Location} — wpisz ten adres w ustawieniach serwera.");
        if (!response.IsSuccessStatusCode)
            throw await ToExceptionAsync(response, ct);
        return response;
    }

    public static async Task<T> ReadAsync<T>(HttpResponseMessage response, CancellationToken ct) =>
        (await response.Content.ReadFromJsonAsync<T>(Json, ct))!;

    private static async Task<ApiException> ToExceptionAsync(HttpResponseMessage response, CancellationToken ct)
    {
        var status = (int)response.StatusCode;
        try
        {
            var problem = await response.Content.ReadFromJsonAsync<Problem>(Json, ct);
            if (problem is not null)
                return new ApiException(status, problem.Code ?? $"http_{status}", problem.Title ?? response.ReasonPhrase ?? "", problem.Errors);
        }
        catch (JsonException)
        {
        }
        return new ApiException(status, $"http_{status}", response.ReasonPhrase ?? "");
    }

    private sealed record Problem(string? Title, string? Code, Dictionary<string, string[]>? Errors);
}
