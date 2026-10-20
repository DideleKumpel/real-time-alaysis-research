using System.Net;
using System.Net.Http.Headers;
using Guardian.APP.Core.Session;

namespace Guardian.APP.Core.Api;

/// <summary>
/// Dokleja access token; przy 401 prosi o jedno odświeżenie (wspólne dla równoległych żądań) i ponawia żądanie.
/// </summary>
public sealed class AuthTokenHandler(TokenState tokens, ITokenRefresher refresher) : DelegatingHandler
{
    protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
    {
        if (request.Content is not null)
            await request.Content.LoadIntoBufferAsync(ct); // treść musi dać się wysłać drugi raz

        var usedToken = tokens.AccessToken;
        Authorize(request, usedToken);
        var response = await base.SendAsync(request, ct);
        if (response.StatusCode != HttpStatusCode.Unauthorized || !await refresher.RefreshAsync(usedToken, ct))
            return response;

        response.Dispose();
        using var retry = await CloneAsync(request, ct);
        Authorize(retry, tokens.AccessToken);
        return await base.SendAsync(retry, ct);
    }

    private static void Authorize(HttpRequestMessage request, string? token) =>
        request.Headers.Authorization = token is null ? null : new AuthenticationHeaderValue("Bearer", token);

    private static async Task<HttpRequestMessage> CloneAsync(HttpRequestMessage request, CancellationToken ct)
    {
        var clone = new HttpRequestMessage(request.Method, request.RequestUri) { Version = request.Version };
        foreach (var header in request.Headers)
            clone.Headers.TryAddWithoutValidation(header.Key, header.Value);
        if (request.Content is not null)
        {
            clone.Content = new ByteArrayContent(await request.Content.ReadAsByteArrayAsync(ct));
            foreach (var header in request.Content.Headers)
                clone.Content.Headers.TryAddWithoutValidation(header.Key, header.Value);
        }
        return clone;
    }
}
