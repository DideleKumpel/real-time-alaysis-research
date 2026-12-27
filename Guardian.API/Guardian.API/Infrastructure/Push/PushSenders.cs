using FirebaseAdmin;
using FirebaseAdmin.Messaging;
using Google.Apis.Auth.OAuth2;
using Guardian.API.Infrastructure.Options;
using Microsoft.Extensions.Options;

namespace Guardian.API.Infrastructure.Push;

/// <summary>Treść powiadomienia — bez danych osobowych i obrazów (trafia przez serwery Google/Apple).</summary>
public sealed record PushMessage(string Title, string Body, IReadOnlyDictionary<string, string> Data);

public interface IPushSender
{
    /// <summary>Wysyła do podanych tokenów; zwraca tokeny, które FCM uznał za nieważne (do usunięcia).</summary>
    Task<IReadOnlyList<string>> SendAsync(IReadOnlyList<string> tokens, PushMessage message, CancellationToken ct);
}

/// <summary>
/// Gdy FCM nie jest dostępny: Push:Enabled = false albo brak pliku klucza Firebase (Push:CredentialsPath).
/// Wiadomości trafiają tylko do logu; przy włączonym push, ale bez klucza, przy starcie pojawia się ostrzeżenie.
/// </summary>
public sealed class LoggingPushSender : IPushSender
{
    private readonly ILogger<LoggingPushSender> _logger;

    public LoggingPushSender(ILogger<LoggingPushSender> logger, IOptions<PushOptions> options)
    {
        _logger = logger;
        var push = options.Value;
        if (push.Enabled)
            logger.LogWarning(
                "Push:Enabled = true, ale brak pliku klucza konta serwisowego Firebase ({Path}) — powiadomienia trafiają tylko do logu.",
                push.CredentialsPath);
    }

    public Task<IReadOnlyList<string>> SendAsync(IReadOnlyList<string> tokens, PushMessage message, CancellationToken ct)
    {
        _logger.LogInformation("Push (bez FCM) do {Count} telefonów: {Title} — {Body}", tokens.Count, message.Title, message.Body);
        return Task.FromResult<IReadOnlyList<string>>([]);
    }
}

public sealed class FcmPushSender : IPushSender
{
    private const int MaxTokensPerRequest = 500; // limit FCM dla wysyłki wielu tokenów

    private readonly FirebaseMessaging _messaging;
    private readonly PushOptions _options;

    public FcmPushSender(IOptions<PushOptions> options)
    {
        _options = options.Value;
        var credential = CredentialFactory.FromFile<ServiceAccountCredential>(_options.CredentialsPath!).ToGoogleCredential();
        var app = FirebaseApp.GetInstance("guardian") ?? FirebaseApp.Create(new AppOptions { Credential = credential }, "guardian");
        _messaging = FirebaseMessaging.GetMessaging(app);
    }

    public async Task<IReadOnlyList<string>> SendAsync(IReadOnlyList<string> tokens, PushMessage message, CancellationToken ct)
    {
        var invalid = new List<string>();
        foreach (var batch in tokens.Chunk(MaxTokensPerRequest))
        {
            var response = await _messaging.SendEachForMulticastAsync(new MulticastMessage
            {
                // SDK telefonu (FirebaseMessaging.getToken) zwraca tokeny rejestracyjne; adresowanie identyfikatorami
                // instalacji (Fids) to nowszy mechanizm — do rozważenia, gdy aplikacja mobilna będzie go używać.
#pragma warning disable CS0618
                Tokens = batch,
#pragma warning restore CS0618
                Notification = new Notification { Title = message.Title, Body = message.Body },
                Data = message.Data,
                Android = new AndroidConfig
                {
                    Priority = Priority.High,
                    Notification = new AndroidNotification { ChannelId = _options.AndroidChannelId },
                },
                Apns = new ApnsConfig
                {
                    Headers = new Dictionary<string, string> { ["apns-priority"] = "10" },
                    Aps = new Aps { Sound = "default" },
                },
            }, ct);

            for (var i = 0; i < response.Responses.Count; i++)
            {
                var error = response.Responses[i].Exception?.MessagingErrorCode;
                if (error is MessagingErrorCode.Unregistered or MessagingErrorCode.InvalidArgument)
                    invalid.Add(batch[i]);
            }
        }
        return invalid;
    }
}
