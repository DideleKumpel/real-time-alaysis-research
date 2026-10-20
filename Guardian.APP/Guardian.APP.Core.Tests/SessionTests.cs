using System.Net;
using Guardian.APP.Core.Api;
using Guardian.APP.Core.Session;

namespace Guardian.APP.Core.Tests;

public sealed class SessionTests
{
    private sealed class Client
    {
        public required StubHandler Server { get; init; }
        public required SessionService Session { get; init; }
        public required GuardianApi Api { get; init; }
        public required MemoryTokenStore Store { get; init; }
        public required TokenState Tokens { get; init; }
        public int RefreshCalls => Server.Requests.Count(r => r.RequestUri!.AbsolutePath.EndsWith("/auth/refresh"));
    }

    /// <summary>Serwer akceptuje tylko access token z ostatniego odświeżenia (wcześniejsze „wygasły”).</summary>
    private static Client Create(string? storedRefreshToken = "refresh-0", Func<HttpRequestMessage, Task<HttpResponseMessage>>? refresh = null)
    {
        var generation = 0;
        var server = new StubHandler(async request =>
        {
            var path = request.RequestUri!.AbsolutePath;
            if (path.EndsWith("/auth/refresh"))
            {
                if (refresh is not null)
                    return await refresh(request);
                await Task.Delay(50); // równoległe żądania czekają na to samo odświeżenie
                return Responses.Json(Responses.Auth((++generation).ToString()));
            }
            if (path.EndsWith("/auth/login"))
                return Responses.Json(Responses.Auth("login"));
            var token = request.Headers.Authorization?.Parameter;
            var valid = token == $"access-{generation}" || (generation == 0 && token == "access-login");
            return valid ? Responses.Json(Responses.Me()) : Responses.Problem(HttpStatusCode.Unauthorized, "unauthorized");
        });
        var settings = new FixedServerSettings();
        var store = new MemoryTokenStore(storedRefreshToken);
        var tokens = new TokenState();
        var session = new SessionService(new AuthApi(new HttpClient(server), settings), store, tokens);
        var api = new GuardianApi(new HttpClient(new AuthTokenHandler(tokens, session) { InnerHandler = server }), settings);
        return new Client { Server = server, Session = session, Api = api, Store = store, Tokens = tokens };
    }

    [Fact]
    public async Task ExpiredAccessToken_IsRefreshedAndRequestRetried()
    {
        var client = Create();
        client.Tokens.AccessToken = "access-old";

        var me = await client.Api.GetMeAsync();

        Assert.Equal("ola@example.com", me.Email);
        Assert.Equal(1, client.RefreshCalls);
        Assert.Equal("refresh-1", client.Store.RefreshToken); // rotacja: nowy refresh token zapisany
    }

    [Fact]
    public async Task ParallelRequests_ShareSingleRefresh()
    {
        var client = Create();
        client.Tokens.AccessToken = "access-old";

        await Task.WhenAll(Enumerable.Range(0, 3).Select(_ => client.Api.GetMeAsync()));

        Assert.Equal(1, client.RefreshCalls);
    }

    [Fact]
    public async Task RejectedRefresh_ExpiresSessionAndClearsToken()
    {
        var client = Create(refresh: _ => Task.FromResult(Responses.Problem(HttpStatusCode.Unauthorized, "invalid_refresh_token")));
        await client.Session.LoginAsync("ola@example.com", "Password123!");
        client.Tokens.AccessToken = "access-old";
        var expired = 0;
        client.Session.SessionExpired += (_, _) => expired++;

        var error = await Assert.ThrowsAsync<ApiException>(() => client.Api.GetMeAsync());

        Assert.Equal(401, error.Status);
        Assert.Equal(1, expired);
        Assert.Null(client.Store.RefreshToken);
        Assert.False(client.Session.IsSignedIn);
    }

    [Fact]
    public async Task Restore_WithoutToken_IsSignedOut()
    {
        var client = Create(storedRefreshToken: null);

        Assert.Equal(RestoreResult.SignedOut, await client.Session.TryRestoreAsync());
        Assert.Empty(client.Server.Requests);
    }

    [Fact]
    public async Task Restore_WithToken_SignsIn()
    {
        var client = Create();

        Assert.Equal(RestoreResult.SignedIn, await client.Session.TryRestoreAsync());
        Assert.Equal("Ola", client.Session.CurrentUser!.FirstName);
        Assert.Equal("access-1", client.Tokens.AccessToken);
    }

    [Fact]
    public async Task Restore_ServerDown_IsOfflineAndKeepsToken()
    {
        var client = Create(refresh: _ => throw new HttpRequestException("Connection refused"));

        Assert.Equal(RestoreResult.Offline, await client.Session.TryRestoreAsync());
        Assert.Equal("refresh-0", client.Store.RefreshToken); // po powrocie sieci sesja da się odtworzyć
    }

    [Fact]
    public async Task Logout_ClearsTokenEvenWhenServerIsDown()
    {
        var server = new StubHandler(request => request.RequestUri!.AbsolutePath.EndsWith("/auth/login")
            ? Task.FromResult(Responses.Json(Responses.Auth("login")))
            : throw new HttpRequestException("Connection refused"));
        var store = new MemoryTokenStore();
        var session = new SessionService(new AuthApi(new HttpClient(server), new FixedServerSettings()), store, new TokenState());
        await session.LoginAsync("ola@example.com", "Password123!");

        await session.LogoutAsync();

        Assert.Null(store.RefreshToken);
    }
}
