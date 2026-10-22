using Guardian.API.Infrastructure.Options;
using MailKit.Net.Smtp;
using MailKit.Security;
using Microsoft.Extensions.Options;
using MimeKit;

namespace Guardian.API.Infrastructure.Email;

/// <summary>Wiadomość do wysłania: treść HTML i tekstowa (dla programów bez HTML).</summary>
public sealed record EmailMessage(string To, string ToName, string Subject, string Html, string Text);

public interface IEmailSender
{
    Task SendAsync(EmailMessage message, CancellationToken ct);
}

internal static class Mime
{
    public static MimeMessage Build(EmailMessage message, EmailOptions options)
    {
        var mime = new MimeMessage();
        mime.From.Add(new MailboxAddress(options.FromName, options.FromAddress));
        mime.To.Add(new MailboxAddress(message.ToName, message.To));
        mime.Subject = message.Subject;
        mime.Body = new BodyBuilder { HtmlBody = message.Html, TextBody = message.Text }.ToMessageBody();
        return mime;
    }
}

/// <summary>Zapis wiadomości jako pliki .eml (środowisko deweloperskie — bez serwera pocztowego).</summary>
public sealed class PickupEmailSender(IOptions<EmailOptions> options, ILogger<PickupEmailSender> logger) : IEmailSender
{
    public async Task SendAsync(EmailMessage message, CancellationToken ct)
    {
        var directory = Path.GetFullPath(options.Value.PickupDirectory);
        Directory.CreateDirectory(directory);
        var safeTo = string.Concat(message.To.Select(c => char.IsLetterOrDigit(c) || c is '.' or '-' ? c : '_'));
        var path = Path.Combine(directory, $"{DateTime.UtcNow:yyyyMMdd-HHmmss-fff}-{safeTo}.eml");
        await Mime.Build(message, options.Value).WriteToAsync(path, ct);
        logger.LogInformation("E-mail „{Subject}” do {To} zapisany w {Path}", message.Subject, message.To, path);
    }
}

/// <summary>Wysyłka przez serwer SMTP (MailKit).</summary>
public sealed class SmtpEmailSender(IOptions<EmailOptions> options, ILogger<SmtpEmailSender> logger) : IEmailSender
{
    public async Task SendAsync(EmailMessage message, CancellationToken ct)
    {
        var settings = options.Value;
        var smtp = settings.Smtp;
        using var client = new SmtpClient();
        var security = smtp.Port == 465 ? SecureSocketOptions.SslOnConnect
            : smtp.UseStartTls ? SecureSocketOptions.StartTls : SecureSocketOptions.None;
        await client.ConnectAsync(smtp.Host!, smtp.Port, security, ct); // Host sprawdzany przy starcie (EmailOptions.Validate)
        if (!string.IsNullOrEmpty(smtp.UserName))
            await client.AuthenticateAsync(smtp.UserName, smtp.Password ?? string.Empty, ct);
        await client.SendAsync(Mime.Build(message, settings), ct);
        await client.DisconnectAsync(quit: true, ct);
        logger.LogInformation("Wysłano e-mail „{Subject}” do {To}", message.Subject, message.To);
    }
}
