using System.Text.Encodings.Web;
using System.Text.Unicode;
using Guardian.API.Infrastructure.Errors;
using Guardian.API.Infrastructure.Options;
using Guardian.API.Services;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.RateLimiting;

namespace Guardian.API.Controllers;

/// <summary>
/// Strony otwierane z linków w e-mailach (przeglądarka): aktywacja konta i ustawienie nowego hasła.
/// Bez JavaScriptu — zwykły formularz HTML.
/// </summary>
[Route("account")]
[AllowAnonymous]
[ApiExplorerSettings(IgnoreApi = true)]
public sealed class AccountPagesController(AccountEmailService accountEmails) : ControllerBase
{
    [HttpGet("confirm-email")]
    public async Task<ContentResult> ConfirmEmail([FromQuery] string? token, CancellationToken ct)
    {
        try
        {
            var email = await accountEmails.ConfirmEmailAsync(token, ct);
            return Page("Konto aktywne", "ok",
                $"<p>Adres <b>{Encode(email)}</b> został potwierdzony.</p>" +
                "<p>Możesz zalogować się w aplikacji Guardian na telefonie lub komputerze.</p>");
        }
        catch (ApiException ex) when (ex.Code == "invalid_token")
        {
            return Page("Link nieaktywny", "error",
                "<p>Link aktywacyjny jest nieprawidłowy, wygasł albo konto zostało już aktywowane.</p>" +
                "<p>Spróbuj się zalogować — jeśli konto nie jest aktywne, aplikacja pozwoli wysłać nowy link.</p>",
                StatusCodes.Status400BadRequest);
        }
    }

    [HttpGet("reset-password")]
    public async Task<ContentResult> ResetPasswordForm([FromQuery] string? token, CancellationToken ct) =>
        await accountEmails.IsResetTokenValidAsync(token, ct)
            ? Form(token!, error: null)
            : InvalidResetLink();

    [HttpPost("reset-password")]
    [EnableRateLimiting(RateLimitOptions.AuthPolicy)]
    [IgnoreAntiforgeryToken] // token z linku jest sekretem formularza
    public async Task<ContentResult> ResetPassword([FromForm] string? token, [FromForm] string? password,
        [FromForm] string? repeat, CancellationToken ct)
    {
        if (password != repeat)
            return Form(token ?? "", "Hasła nie są takie same.");
        try
        {
            var email = await accountEmails.ResetPasswordAsync(token, password, ct);
            return Page("Hasło zmienione", "ok",
                $"<p>Nowe hasło do konta <b>{Encode(email)}</b> zostało ustawione.</p>" +
                "<p>Ze względów bezpieczeństwa wylogowaliśmy wszystkie urządzenia — zaloguj się ponownie nowym hasłem.</p>");
        }
        catch (ValidationException)
        {
            return Form(token ?? "", $"Hasło musi mieć od {AccountEmailService.MinPasswordLength} do {AccountEmailService.MaxPasswordLength} znaków.");
        }
        catch (ApiException ex) when (ex.Code == "invalid_token")
        {
            return InvalidResetLink();
        }
    }

    private ContentResult InvalidResetLink() => Page("Link nieaktywny", "error",
        "<p>Link do zmiany hasła jest nieprawidłowy, wygasł albo został już użyty.</p>" +
        "<p>W aplikacji Guardian wybierz „Nie pamiętasz hasła?”, aby wysłać nowy link.</p>",
        StatusCodes.Status400BadRequest);

    private ContentResult Form(string token, string? error) => Page("Ustaw nowe hasło", null, $"""
        {(error is null ? "" : $"<p class=\"msg error\">{Encode(error)}</p>")}
        <form method="post" action="/account/reset-password">
          <input type="hidden" name="token" value="{Encode(token)}">
          <label>Nowe hasło (min. {AccountEmailService.MinPasswordLength} znaków)
            <input type="password" name="password" minlength="{AccountEmailService.MinPasswordLength}" maxlength="{AccountEmailService.MaxPasswordLength}" required autocomplete="new-password" autofocus>
          </label>
          <label>Powtórz hasło
            <input type="password" name="repeat" minlength="{AccountEmailService.MinPasswordLength}" maxlength="{AccountEmailService.MaxPasswordLength}" required autocomplete="new-password">
          </label>
          <label class="show"><input type="checkbox" onclick="for (const f of document.querySelectorAll('input[name=password],input[name=repeat]')) f.type = this.checked ? 'text' : 'password'"> Pokaż hasło</label>
          <button type="submit">Zapisz nowe hasło</button>
        </form>
        """);

    // Polskie litery bez zamiany na encje (czytelne źródło strony); znaki specjalne HTML nadal kodowane.
    private static readonly HtmlEncoder Html = HtmlEncoder.Create(UnicodeRanges.All);

    private static string Encode(string value) => Html.Encode(value);

    /// <summary>Strona w kolorach aplikacji (ciemny motyw, akcent #2563EB).</summary>
    private ContentResult Page(string title, string? kind, string body, int status = StatusCodes.Status200OK)
    {
        var badge = kind switch
        {
            "ok" => "<div class=\"badge ok\">✓</div>",
            "error" => "<div class=\"badge error\">!</div>",
            _ => "",
        };
        var html = $$"""
            <!doctype html>
            <html lang="pl">
            <head>
              <meta charset="utf-8">
              <meta name="viewport" content="width=device-width, initial-scale=1">
              <meta name="robots" content="noindex">
              <title>{{Encode(title)}} · Guardian</title>
              <style>
                body { margin: 0; min-height: 100vh; display: grid; place-items: center; background: #0f172a; color: #f8fafc;
                       font-family: "Segoe UI", system-ui, Arial, sans-serif; padding: 16px; box-sizing: border-box; }
                .card { width: 100%; max-width: 440px; background: #111827; border: 1px solid #1f2a3d; border-radius: 16px; padding: 28px; }
                .brand { color: #93c5fd; font-weight: 600; letter-spacing: .5px; margin-bottom: 12px; }
                h1 { font-size: 22px; margin: 8px 0 12px; }
                p { color: #cbd5e1; line-height: 1.5; }
                .badge { width: 44px; height: 44px; border-radius: 12px; display: grid; place-items: center; font-size: 24px; font-weight: 700; }
                .badge.ok { background: #052e1a; color: #22c55e; } .badge.error { background: #3b0a0a; color: #fca5a5; }
                label { display: block; color: #94a3b8; font-size: 14px; margin: 14px 0 0; }
                input[type=password], input[type=text] { width: 100%; box-sizing: border-box; margin-top: 6px; padding: 12px; border-radius: 10px;
                       border: 1px solid #334155; background: #0b1220; color: #f8fafc; font-size: 15px; }
                label.show { display: flex; gap: 8px; align-items: center; }
                button { width: 100%; margin-top: 20px; padding: 12px; border: 0; border-radius: 10px; background: #2563eb; color: #fff;
                         font-size: 15px; font-weight: 600; cursor: pointer; }
                button:hover { background: #1d4ed8; }
                .msg.error { background: #3b0a0a; border: 1px solid #7f1d1d; color: #fca5a5; padding: 10px 12px; border-radius: 10px; }
              </style>
            </head>
            <body>
              <main class="card">
                <div class="brand">🛡️ GUARDIAN</div>
                {{badge}}
                <h1>{{Encode(title)}}</h1>
                {{body}}
              </main>
            </body>
            </html>
            """;
        return new ContentResult { Content = html, ContentType = "text/html; charset=utf-8", StatusCode = status };
    }
}
