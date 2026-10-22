using System.Net;
using System.Net.Http.Json;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Enums;
using Guardian.API.Tests.Infrastructure;

namespace Guardian.API.Tests;

/// <summary>Aktywacja konta linkiem z e-maila i reset zapomnianego hasła.</summary>
public sealed class AccountEmailTests(ApiFactory factory) : ApiTestBase(factory)
{
    private async Task<HttpResponseMessage> RegisterPendingAsync(string email)
    {
        Factory.EmailOptions.RequireConfirmation = true;
        return await Anonymous().PostJsonAsync("/api/v1/auth/register",
            new { email, password = Password, firstName = "Ewa", lastName = "Nowak" });
    }

    private Task<HttpResponseMessage> Login(string email, string password = Password) =>
        Anonymous().PostJsonAsync("/api/v1/auth/login", new { email, password });

    [Fact]
    public async Task Register_RequiresActivation_ThenLinkActivatesOnce()
    {
        var register = await RegisterPendingAsync("Ewa@Example.com");

        var pending = await register.ReadAsync<RegisterPendingResponse>(HttpStatusCode.Accepted);
        Assert.Equal(("ewa@example.com", true), (pending.Email, pending.ConfirmationRequired));
        await (await Login("ewa@example.com")).ShouldFail(HttpStatusCode.Forbidden, "email_not_confirmed");
        // Złe hasło do nieaktywnego konta — zwykły błąd logowania (nie zdradzamy stanu konta).
        await (await Login("ewa@example.com", "Wrong123!")).ShouldFail(HttpStatusCode.Unauthorized, "invalid_credentials");

        var mail = Factory.Email.LastTo("ewa@example.com");
        Assert.Contains("aktywuj", mail.Subject, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("Cześć Ewa", mail.Text);
        var link = FakeEmailSender.LinkPath(mail);
        Assert.StartsWith("/account/confirm-email?token=", link);

        var page = await Anonymous().GetAsync(link);
        Assert.Equal(HttpStatusCode.OK, page.StatusCode);
        Assert.Equal("text/html", page.Content.Headers.ContentType?.MediaType);
        Assert.Contains("Konto aktywne", await page.Content.ReadAsStringAsync());

        await LoginAsync("ewa@example.com");
        Assert.Equal(HttpStatusCode.BadRequest, (await Anonymous().GetAsync(link)).StatusCode); // link jednorazowy
    }

    [Fact]
    public async Task ResendConfirmation_OnlyForUnconfirmed_AndInvalidatesOldLink()
    {
        await RegisterPendingAsync("ola@example.com");
        var first = FakeEmailSender.LinkPath(Factory.Email.LastTo("ola@example.com"));

        await (await Anonymous().PostJsonAsync("/api/v1/auth/resend-confirmation", new { email = "nikt@example.com" }))
            .ShouldBe(HttpStatusCode.NoContent);
        await (await Anonymous().PostJsonAsync("/api/v1/auth/resend-confirmation", new { email = "OLA@example.com" }))
            .ShouldBe(HttpStatusCode.NoContent);

        Assert.Equal(2, Factory.Email.Sent.Count);
        Assert.Equal(HttpStatusCode.BadRequest, (await Anonymous().GetAsync(first)).StatusCode);
        var second = FakeEmailSender.LinkPath(Factory.Email.LastTo("ola@example.com"));
        Assert.Equal(HttpStatusCode.OK, (await Anonymous().GetAsync(second)).StatusCode);

        await Anonymous().PostJsonAsync("/api/v1/auth/resend-confirmation", new { email = "ola@example.com" });
        Assert.Equal(2, Factory.Email.Sent.Count); // konto już aktywne — bez kolejnego e-maila
    }

    [Fact]
    public async Task ForgotPassword_LinkSetsNewPassword_RevokesSessions_AndWorksOnce()
    {
        var user = await RegisterAsync("jan@example.com");

        await (await Anonymous().PostJsonAsync("/api/v1/auth/forgot-password", new { email = "nieznany@example.com" }))
            .ShouldBe(HttpStatusCode.NoContent);
        Assert.Empty(Factory.Email.Sent); // nie zdradzamy, które konta istnieją — odpowiedź taka sama
        await (await Anonymous().PostJsonAsync("/api/v1/auth/forgot-password", new { email = "jan@example.com" }))
            .ShouldBe(HttpStatusCode.NoContent);

        var mail = Factory.Email.LastTo("jan@example.com");
        var token = FakeEmailSender.Token(mail);
        var form = await Anonymous().GetAsync(FakeEmailSender.LinkPath(mail));
        Assert.Contains("<form", await form.Content.ReadAsStringAsync());

        var tooShort = await Anonymous().PostJsonAsync("/api/v1/auth/reset-password", new { token, newPassword = "krotkie" });
        await tooShort.ShouldFail(HttpStatusCode.BadRequest, "validation_failed");
        await (await Anonymous().PostJsonAsync("/api/v1/auth/reset-password", new { token, newPassword = "NoweHaslo1!" }))
            .ShouldBe(HttpStatusCode.NoContent);

        var refresh = await Anonymous().PostJsonAsync("/api/v1/auth/refresh", new { refreshToken = user.Auth.RefreshToken });
        await refresh.ShouldFail(HttpStatusCode.Unauthorized, "invalid_refresh_token");
        await LoginAsync("jan@example.com", "NoweHaslo1!");
        await (await Login("jan@example.com")).ShouldFail(HttpStatusCode.Unauthorized, "invalid_credentials");

        var again = await Anonymous().PostJsonAsync("/api/v1/auth/reset-password", new { token, newPassword = "Inne12345!" });
        await again.ShouldFail(HttpStatusCode.BadRequest, "invalid_token");
    }

    [Fact]
    public async Task ResetPasswordPage_FormPost_ConfirmsEmailOfUnactivatedAccount()
    {
        await RegisterPendingAsync("kasia@example.com");
        await Anonymous().PostJsonAsync("/api/v1/auth/forgot-password", new { email = "kasia@example.com" });
        var token = FakeEmailSender.Token(Factory.Email.LastTo("kasia@example.com"));

        var mismatch = await Anonymous().PostAsync("/account/reset-password", new FormUrlEncodedContent(new Dictionary<string, string>
        {
            ["token"] = token, ["password"] = "NoweHaslo1!", ["repeat"] = "Inne12345!",
        }));
        Assert.Contains("nie są takie same", await mismatch.Content.ReadAsStringAsync());

        var ok = await Anonymous().PostAsync("/account/reset-password", new FormUrlEncodedContent(new Dictionary<string, string>
        {
            ["token"] = token, ["password"] = "NoweHaslo1!", ["repeat"] = "NoweHaslo1!",
        }));
        Assert.Contains("Hasło zmienione", await ok.Content.ReadAsStringAsync());
        await LoginAsync("kasia@example.com", "NoweHaslo1!"); // reset z e-maila potwierdza też adres
    }

    [Fact]
    public async Task MemberCreatedByAdmin_GetsActivationEmail()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        Factory.EmailOptions.RequireConfirmation = true;

        var response = await owner.Client.PostJsonAsync($"/api/v1/families/{familyId}/members",
            new { email = "domownik@example.com", firstName = "Ola", lastName = "Nowak", password = Password, role = FamilyRole.Member });

        var member = await response.ReadAsync<MemberDto>(HttpStatusCode.Created);
        Assert.False(member.EmailConfirmed);
        await (await Login("domownik@example.com")).ShouldFail(HttpStatusCode.Forbidden, "email_not_confirmed");
        await Anonymous().GetAsync(FakeEmailSender.LinkPath(Factory.Email.LastTo("domownik@example.com")));
        await LoginAsync("domownik@example.com");
        var members = await owner.Client.GetJsonAsync<List<MemberDto>>($"/api/v1/families/{familyId}/members");
        Assert.True(members.Single(m => m.Email == "domownik@example.com").EmailConfirmed);
    }
}
