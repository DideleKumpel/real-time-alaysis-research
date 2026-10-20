using System.Net;
using Guardian.APP.Core.Api;

namespace Guardian.APP.Core.Tests;

public sealed class ApiHttpTests
{
    private static AuthApi Api(Func<HttpRequestMessage, Task<HttpResponseMessage>> respond) =>
        new(new HttpClient(new StubHandler(respond)), new FixedServerSettings());

    [Fact]
    public async Task ProblemDetails_MappedToApiExceptionAndPolishMessage()
    {
        var api = Api(_ => Task.FromResult(Responses.Problem(HttpStatusCode.Unauthorized, "invalid_credentials")));

        var error = await Assert.ThrowsAsync<ApiException>(() => api.LoginAsync("x@example.com", "bad"));

        Assert.Equal(("invalid_credentials", 401), (error.Code, error.Status));
        Assert.Equal("Nieprawidłowy e-mail lub hasło.", ErrorMessages.Describe(error));
    }

    [Fact]
    public async Task ValidationErrors_ShownToUser()
    {
        var api = Api(_ => Task.FromResult(Responses.Problem(HttpStatusCode.BadRequest, "validation_failed",
            new Dictionary<string, string[]> { ["password"] = ["Hasło musi mieć co najmniej 8 znaków."] })));

        var error = await Assert.ThrowsAsync<ApiException>(() => api.LoginAsync("x@example.com", "short"));

        Assert.Equal("Hasło musi mieć co najmniej 8 znaków.", ErrorMessages.Describe(error));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ServerDownOr5xx_IsUnavailable(bool connectionRefused)
    {
        var api = Api(_ => connectionRefused
            ? throw new HttpRequestException("Connection refused")
            : Task.FromResult(new HttpResponseMessage(HttpStatusCode.ServiceUnavailable)));

        var error = await Assert.ThrowsAsync<ApiUnavailableException>(() => api.HealthAsync());

        Assert.StartsWith("Brak połączenia z serwerem", ErrorMessages.Describe(error));
    }

    [Fact]
    public async Task HttpsRedirect_ExplainsWhichAddressToUse()
    {
        var api = Api(_ => Task.FromResult(new HttpResponseMessage(HttpStatusCode.TemporaryRedirect)
        {
            Headers = { Location = new Uri("https://localhost:7000/health") },
        }));

        var error = await Assert.ThrowsAsync<ApiException>(() => api.HealthAsync());

        Assert.Contains("https://localhost:7000/health", error.Message);
    }

    [Fact]
    public async Task Health_UsesRootPathWithoutApiPrefix()
    {
        HttpRequestMessage? seen = null;
        var api = Api(request =>
        {
            seen = request;
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent("Healthy") });
        });

        Assert.True(await api.HealthAsync());
        Assert.Equal("http://api.test/health", seen!.RequestUri!.ToString());
    }
}
