using System.Text.Encodings.Web;
using System.Text.Unicode;
using Guardian.API.Infrastructure.Email;

namespace Guardian.API.Services;

/// <summary>Treść e-maili (HTML + tekst) w kolorach aplikacji Guardian.</summary>
public static class EmailTemplates
{
    public static EmailMessage Confirmation(string email, string firstName, string link, int validHours) => Build(
        email, firstName,
        subject: "Guardian — aktywuj konto",
        heading: "Aktywuj konto Guardian",
        body: "Dziękujemy za założenie konta. Kliknij przycisk poniżej, aby potwierdzić adres e-mail i aktywować konto.",
        action: "Aktywuj konto",
        link: link,
        footer: $"Link jest ważny przez {validHours} godz. Jeśli to nie Ty zakładałeś konto, zignoruj tę wiadomość.");

    public static EmailMessage PasswordReset(string email, string firstName, string link, int validMinutes) => Build(
        email, firstName,
        subject: "Guardian — ustaw nowe hasło",
        heading: "Reset hasła",
        body: "Otrzymaliśmy prośbę o zmianę hasła do Twojego konta Guardian. Kliknij przycisk poniżej, aby ustawić nowe hasło.",
        action: "Ustaw nowe hasło",
        link: link,
        footer: $"Link jest ważny przez {validMinutes} min i działa tylko raz. Jeśli to nie Ty prosiłeś o zmianę hasła, "
                + "zignoruj tę wiadomość — obecne hasło pozostaje bez zmian.");

    private static EmailMessage Build(string email, string firstName, string subject, string heading, string body,
        string action, string link, string footer)
    {
        var h = HtmlEncoder.Create(UnicodeRanges.All); // polskie litery bez encji, znaki HTML kodowane
        var greeting = string.IsNullOrWhiteSpace(firstName) ? "Dzień dobry," : $"Cześć {firstName},";
        var html = $"""
            <!doctype html>
            <html lang="pl"><body style="margin:0;padding:24px;background:#0f172a;font-family:Segoe UI,Arial,sans-serif;color:#f8fafc">
              <div style="max-width:520px;margin:0 auto;background:#111827;border:1px solid #1f2a3d;border-radius:16px;padding:28px">
                <div style="font-size:22px;font-weight:600;margin-bottom:4px">🛡️ Guardian</div>
                <h1 style="font-size:20px;margin:16px 0 8px">{h.Encode(heading)}</h1>
                <p style="color:#cbd5e1;line-height:1.5">{h.Encode(greeting)}</p>
                <p style="color:#cbd5e1;line-height:1.5">{h.Encode(body)}</p>
                <p style="margin:24px 0">
                  <a href="{h.Encode(link)}" style="background:#2563eb;color:#ffffff;text-decoration:none;padding:12px 22px;border-radius:10px;font-weight:600;display:inline-block">{h.Encode(action)}</a>
                </p>
                <p style="color:#94a3b8;font-size:13px;line-height:1.5">Jeśli przycisk nie działa, skopiuj ten adres do przeglądarki:<br>
                  <span style="color:#93c5fd;word-break:break-all">{h.Encode(link)}</span></p>
                <p style="color:#64748b;font-size:12px;line-height:1.5;margin-top:24px">{h.Encode(footer)}</p>
              </div>
            </body></html>
            """;
        var text = $"{greeting}\n\n{body}\n\n{action}: {link}\n\n{footer}\n\n— Guardian";
        return new EmailMessage(email, firstName, subject, html, text);
    }
}
