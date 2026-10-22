using System.Net;
using Guardian.API.Models.Dtos;
using Guardian.APP.Core.Api;

namespace Guardian.APP.Core.Tests;

/// <summary>Aktywacja konta i reset hasła po stronie aplikacji mobilnej.</summary>
public sealed class AccountEmailTests
{
    private static AuthApi Api(Func<HttpRequestMessage, Task<HttpResponseMessage>> respond) =>
        new(new HttpClient(new StubHandler(respond)), new FixedServerSettings());

    [Fact]
    public async Task Register_Accepted_ThrowsConfirmationRequired()
    {
        var api = Api(_ => Task.FromResult(Responses.Json(new RegisterPendingResponse("ola@example.com", true), HttpStatusCode.Accepted)));

        var pending = await Assert.ThrowsAsync<ConfirmationRequiredException>(() => api.RegisterAsync(new RegisterRequest
        {
            Email = "ola@example.com", Password = "Password123!", FirstName = "Ola", LastName = "Nowak",
        }));

        Assert.Equal("ola@example.com", pending.Email);
        Assert.Contains("link aktywacyjny", pending.Message);
    }

    [Fact]
    public async Task ForgotPassword_AndResend_PostEmailToApi()
    {
        var calls = new List<(string Path, string Body)>();
        var api = Api(async request =>
        {
            calls.Add((request.RequestUri!.AbsolutePath, await request.Content!.ReadAsStringAsync()));
            return new HttpResponseMessage(HttpStatusCode.NoContent);
        });

        await api.ForgotPasswordAsync(" ola@example.com ");
        await api.ResendConfirmationAsync("ola@example.com");

        Assert.Equal(["/api/v1/auth/forgot-password", "/api/v1/auth/resend-confirmation"], calls.Select(c => c.Path));
        Assert.All(calls, c => Assert.Contains("\"email\":\"ola@example.com\"", c.Body));
    }

    [Fact]
    public void NewErrorCodes_HavePolishMessages()
    {
        Assert.Contains("nie zostało aktywowane", ErrorMessages.Describe(new ApiException(403, "email_not_confirmed", "x")));
        Assert.Contains("wygasł", ErrorMessages.Describe(new ApiException(400, "invalid_token", "x")));
    }
}
