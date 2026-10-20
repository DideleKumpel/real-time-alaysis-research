using System.Net;
using System.Net.Http.Json;
using Guardian.API.Models.Dtos;
using Guardian.APP.Core.Api;
using Guardian.APP.Core.Session;

namespace Guardian.APP.Core.Tests;

/// <summary>Serwer zastępczy: odpowiedź wyliczana z żądania.</summary>
public sealed class StubHandler(Func<HttpRequestMessage, Task<HttpResponseMessage>> respond) : HttpMessageHandler
{
    public List<HttpRequestMessage> Requests { get; } = [];

    protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
    {
        lock (Requests)
            Requests.Add(request);
        return respond(request);
    }
}

public sealed class MemoryTokenStore(string? refreshToken = null) : ITokenStore
{
    public string? RefreshToken { get; private set; } = refreshToken;

    public Task<string?> GetRefreshTokenAsync() => Task.FromResult(RefreshToken);

    public Task SetRefreshTokenAsync(string? refreshToken)
    {
        RefreshToken = refreshToken;
        return Task.CompletedTask;
    }
}

public sealed class FixedServerSettings : IServerSettings
{
    public string BaseUrl { get; set; } = "http://api.test";
}

public static class Responses
{
    public static HttpResponseMessage Json(object body, HttpStatusCode status = HttpStatusCode.OK) =>
        new(status) { Content = JsonContent.Create(body, body.GetType(), options: ApiHttp.Json) };

    public static HttpResponseMessage Problem(HttpStatusCode status, string code, Dictionary<string, string[]>? errors = null) =>
        Json(new { status = (int)status, title = "błąd", code, errors }, status);

    public static AuthResponse Auth(string suffix) => new(
        $"access-{suffix}", DateTime.UtcNow.AddMinutes(15), $"refresh-{suffix}", DateTime.UtcNow.AddDays(30),
        new UserDto(Guid.Parse("01900000-0000-7000-8000-000000000001"), "ola@example.com", "Ola", "Nowak"));

    public static MeResponse Me() => new(Guid.Parse("01900000-0000-7000-8000-000000000001"), "ola@example.com", "Ola", "Nowak", []);
}
