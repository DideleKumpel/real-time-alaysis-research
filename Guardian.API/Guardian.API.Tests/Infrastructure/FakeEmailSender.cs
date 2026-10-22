using System.Collections.Concurrent;
using System.Text.RegularExpressions;
using Guardian.API.Infrastructure.Email;

namespace Guardian.API.Tests.Infrastructure;

/// <summary>Nadawca e-maili do testów: zapisuje wiadomości zamiast je wysyłać.</summary>
public sealed partial class FakeEmailSender : IEmailSender
{
    private readonly ConcurrentQueue<EmailMessage> _sent = new();

    public IReadOnlyList<EmailMessage> Sent => [.. _sent];

    public Task SendAsync(EmailMessage message, CancellationToken ct)
    {
        _sent.Enqueue(message);
        return Task.CompletedTask;
    }

    public void Clear() => _sent.Clear();

    /// <summary>Ostatnia wiadomość do danego adresu.</summary>
    public EmailMessage LastTo(string email) =>
        Sent.Last(m => string.Equals(m.To, email, StringComparison.OrdinalIgnoreCase));

    /// <summary>Ścieżka z linku w wiadomości, np. <c>/account/confirm-email?token=…</c>.</summary>
    public static string LinkPath(EmailMessage message) => new Uri(LinkPattern().Match(message.Text).Value).PathAndQuery;

    public static string Token(EmailMessage message) => TokenPattern().Match(message.Text).Groups[1].Value;

    [GeneratedRegex(@"https?://\S+token=[A-Za-z0-9_\-]+")]
    private static partial Regex LinkPattern();

    [GeneratedRegex(@"token=([A-Za-z0-9_\-]+)")]
    private static partial Regex TokenPattern();
}
