using System.Net;
using System.Net.Http.Json;
using Guardian.API.Models.Dtos;
using Guardian.API.Tests.Infrastructure;
using Microsoft.EntityFrameworkCore;

namespace Guardian.API.Tests;

public sealed class AuthTests(ApiFactory factory) : ApiTestBase(factory)
{
    [Fact]
    public async Task Register_ThenLogin_ThenMe()
    {
        var user = await RegisterAsync("Dawid@Example.com", "Dawid", "M.");

        Assert.Equal("dawid@example.com", user.Auth.User.Email);
        var login = await LoginAsync("dawid@example.com");
        var me = await login.Client.GetJsonAsync<MeResponse>("/api/v1/me");
        Assert.Equal(user.Id, me.Id);
        Assert.Empty(me.Families);
    }

    [Fact]
    public async Task Register_DuplicateEmailWithDifferentCase_Returns409()
    {
        await RegisterAsync("anna@example.com");

        var response = await Anonymous().PostJsonAsync("/api/v1/auth/register",
            new { email = "ANNA@example.com", password = Password, firstName = "A", lastName = "B" });

        await response.ShouldFail(HttpStatusCode.Conflict, "email_taken");
    }

    [Fact]
    public async Task Register_ShortPassword_ReturnsValidationProblem()
    {
        var response = await Anonymous().PostJsonAsync("/api/v1/auth/register",
            new { email = "x@example.com", password = "short", firstName = "A", lastName = "B" });

        await response.ShouldFail(HttpStatusCode.BadRequest, "validation_failed");
        Assert.Contains("\"password\"", await response.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task Login_WrongPasswordAndUnknownEmail_SameError()
    {
        await RegisterAsync("ola@example.com");

        var wrongPassword = await Anonymous().PostJsonAsync("/api/v1/auth/login", new { email = "ola@example.com", password = "WrongPass1!" });
        var unknownEmail = await Anonymous().PostJsonAsync("/api/v1/auth/login", new { email = "nobody@example.com", password = Password });

        await wrongPassword.ShouldFail(HttpStatusCode.Unauthorized, "invalid_credentials");
        await unknownEmail.ShouldFail(HttpStatusCode.Unauthorized, "invalid_credentials");
    }

    [Fact]
    public async Task Login_DisabledAccount_Returns403()
    {
        var user = await RegisterAsync();
        await WithDbAsync(db => db.Users.Where(u => u.Id == user.Id).ExecuteUpdateAsync(s => s.SetProperty(u => u.IsActive, false)));

        var response = await Anonymous().PostJsonAsync("/api/v1/auth/login", new { email = user.Email, password = Password });

        await response.ShouldFail(HttpStatusCode.Forbidden, "account_disabled");
    }

    [Fact]
    public async Task Refresh_RotatesToken_OldTokenStopsWorking()
    {
        var user = await RegisterAsync();

        var first = await Anonymous().PostJsonAsync("/api/v1/auth/refresh", new { refreshToken = user.Auth.RefreshToken });
        var rotated = await first.ReadAsync<AuthResponse>();
        var reused = await Anonymous().PostJsonAsync("/api/v1/auth/refresh", new { refreshToken = user.Auth.RefreshToken });

        Assert.NotEqual(user.Auth.RefreshToken, rotated.RefreshToken);
        await reused.ShouldFail(HttpStatusCode.Unauthorized, "invalid_refresh_token");
    }

    [Fact]
    public async Task Refresh_ReuseOfRevokedToken_RevokesAllTokens()
    {
        var user = await RegisterAsync();
        var rotated = await (await Anonymous().PostJsonAsync("/api/v1/auth/refresh", new { refreshToken = user.Auth.RefreshToken }))
            .ReadAsync<AuthResponse>();

        // Ktoś używa starego (wykradzionego) tokenu → unieważnione zostają wszystkie, także nowy.
        await Anonymous().PostJsonAsync("/api/v1/auth/refresh", new { refreshToken = user.Auth.RefreshToken });
        var legit = await Anonymous().PostJsonAsync("/api/v1/auth/refresh", new { refreshToken = rotated.RefreshToken });

        await legit.ShouldFail(HttpStatusCode.Unauthorized, "invalid_refresh_token");
    }

    [Fact]
    public async Task Logout_RevokesToken_AndIsIdempotent()
    {
        var user = await RegisterAsync();

        await (await Anonymous().PostJsonAsync("/api/v1/auth/logout", new { refreshToken = user.Auth.RefreshToken })).ShouldBe(HttpStatusCode.NoContent);
        await (await Anonymous().PostJsonAsync("/api/v1/auth/logout", new { refreshToken = "unknown" })).ShouldBe(HttpStatusCode.NoContent);
        var refresh = await Anonymous().PostJsonAsync("/api/v1/auth/refresh", new { refreshToken = user.Auth.RefreshToken });

        await refresh.ShouldFail(HttpStatusCode.Unauthorized, "invalid_refresh_token");
    }

    [Fact]
    public async Task Me_WithoutToken_Returns401()
    {
        var response = await Anonymous().GetAsync("/api/v1/me");

        await response.ShouldFail(HttpStatusCode.Unauthorized, "unauthorized");
    }

    [Fact]
    public async Task UpdateMe_ChangesNames()
    {
        var user = await RegisterAsync();

        var updated = await (await user.Client.PatchJsonAsync("/api/v1/me", new { firstName = "  Piotr " })).ReadAsync<UserDto>();

        Assert.Equal("Piotr", updated.FirstName);
        Assert.Equal("Kowalski", updated.LastName);
    }

    [Fact]
    public async Task ChangePassword_RequiresCurrent_AndRevokesRefreshTokens()
    {
        var user = await RegisterAsync();

        var wrong = await user.Client.PostJsonAsync("/api/v1/me/password", new { currentPassword = "Wrong123!", newPassword = "NewPassword1!" });
        await wrong.ShouldFail(HttpStatusCode.BadRequest, "validation_failed");

        var ok = await user.Client.PostJsonAsync("/api/v1/me/password", new { currentPassword = Password, newPassword = "NewPassword1!" });
        await ok.ShouldBe(HttpStatusCode.NoContent);

        var refresh = await Anonymous().PostJsonAsync("/api/v1/auth/refresh", new { refreshToken = user.Auth.RefreshToken });
        await refresh.ShouldFail(HttpStatusCode.Unauthorized, "invalid_refresh_token");
        await LoginAsync(user.Email, "NewPassword1!");
    }

    [Fact]
    public async Task ChangeEmail_RequiresPassword_RejectsTaken_ThenLoginWithNewEmail()
    {
        await RegisterAsync("zajety@example.com");
        var user = await RegisterAsync("stary@example.com");

        var wrong = await user.Client.PostJsonAsync("/api/v1/me/email", new { email = "nowy@example.com", password = "Wrong123!" });
        await wrong.ShouldFail(HttpStatusCode.BadRequest, "validation_failed");

        var taken = await user.Client.PostJsonAsync("/api/v1/me/email", new { email = "ZAJETY@example.com", password = Password });
        await taken.ShouldFail(HttpStatusCode.Conflict, "email_taken");

        var ok = await user.Client.PostJsonAsync("/api/v1/me/email", new { email = "Nowy@Example.com", password = Password });
        await ok.ShouldBe(HttpStatusCode.OK);
        Assert.Equal("nowy@example.com", (await ok.Content.ReadFromJsonAsync<UserDto>())!.Email);

        await LoginAsync("nowy@example.com");
        var old = await Anonymous().PostJsonAsync("/api/v1/auth/login", new { email = "stary@example.com", password = Password });
        Assert.Equal(HttpStatusCode.Unauthorized, old.StatusCode);
    }
}
