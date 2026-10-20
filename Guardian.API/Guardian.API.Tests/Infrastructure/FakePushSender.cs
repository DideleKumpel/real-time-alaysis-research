using System.Collections.Concurrent;
using Guardian.API.Infrastructure.Push;

namespace Guardian.API.Tests.Infrastructure;

public sealed record SentPush(IReadOnlyList<string> Tokens, PushMessage Message);

/// <summary>Nadawca push do testów: zapisuje wiadomości; tokeny z <see cref="InvalidTokens"/> zgłasza jako nieważne.</summary>
public sealed class FakePushSender : IPushSender
{
    private readonly ConcurrentQueue<SentPush> _sent = new();

    public HashSet<string> InvalidTokens { get; } = [];
    public TimeSpan Delay { get; set; } = TimeSpan.Zero;

    public IReadOnlyList<SentPush> Sent => [.. _sent];

    public async Task<IReadOnlyList<string>> SendAsync(IReadOnlyList<string> tokens, PushMessage message, CancellationToken ct)
    {
        if (Delay > TimeSpan.Zero)
            await Task.Delay(Delay, ct);
        _sent.Enqueue(new SentPush(tokens, message));
        return tokens.Where(InvalidTokens.Contains).ToList();
    }

    public void Clear()
    {
        _sent.Clear();
        InvalidTokens.Clear();
        Delay = TimeSpan.Zero;
    }

    /// <summary>Wysyłka idzie w tle (BackgroundService) — czekamy, aż dotrze.</summary>
    public async Task<SentPush> WaitForAsync(Func<SentPush, bool> match, TimeSpan? timeout = null)
    {
        var deadline = DateTime.UtcNow + (timeout ?? TimeSpan.FromSeconds(10));
        while (DateTime.UtcNow < deadline)
        {
            var found = _sent.FirstOrDefault(match);
            if (found is not null)
                return found;
            await Task.Delay(50);
        }
        throw new TimeoutException("Nie wysłano oczekiwanego powiadomienia push.");
    }
}
