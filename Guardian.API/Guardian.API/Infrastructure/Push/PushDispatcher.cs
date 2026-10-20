using System.Threading.Channels;
using Guardian.API.Data;
using Guardian.API.Models.Entities;
using Guardian.API.Models.Enums;
using Microsoft.EntityFrameworkCore;

namespace Guardian.API.Infrastructure.Push;

/// <summary>Zadanie wysyłki: nowy incydent albo wynik przetworzenia zdjęcia twarzy z telefonu.</summary>
public abstract record PushJob;

public sealed record IncidentPushJob(Guid IncidentId) : PushJob;

public sealed record FaceSamplePushJob(Guid SampleId) : PushJob;

/// <summary>Kolejka w pamięci — zapis nie czeka na FCM (odpowiedź dla stacji jest natychmiastowa).</summary>
public sealed class PushQueue
{
    private readonly Channel<PushJob> _channel = Channel.CreateUnbounded<PushJob>(new UnboundedChannelOptions { SingleReader = true });

    public void Enqueue(PushJob job) => _channel.Writer.TryWrite(job);

    public IAsyncEnumerable<PushJob> ReadAllAsync(CancellationToken ct) => _channel.Reader.ReadAllAsync(ct);
}

/// <summary>
/// Czyta kolejkę, wybiera odbiorców i wysyła przez <see cref="IPushSender"/>. Nieważne tokeny są usuwane.
/// Po restarcie API niewysłane powiadomienia przepadają — incydent i tak jest widoczny w aplikacji.
/// </summary>
public sealed class PushDispatcher(PushQueue queue, IServiceScopeFactory scopes, ILogger<PushDispatcher> logger) : BackgroundService
{
    private static readonly TimeSpan RetryDelay = TimeSpan.FromSeconds(5);

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        await foreach (var job in queue.ReadAllAsync(stoppingToken))
        {
            for (var attempt = 1; attempt <= 2; attempt++)
            {
                try
                {
                    await DispatchAsync(job, stoppingToken);
                    break;
                }
                catch (OperationCanceledException) when (stoppingToken.IsCancellationRequested)
                {
                    return;
                }
                catch (Exception ex) when (attempt == 1)
                {
                    logger.LogWarning(ex, "Wysyłka push {Job} nie powiodła się — ponowienie za {Delay}", job, RetryDelay);
                    await Task.Delay(RetryDelay, stoppingToken);
                }
                catch (Exception ex)
                {
                    logger.LogError(ex, "Wysyłka push {Job} nie powiodła się", job);
                }
            }
        }
    }

    private async Task DispatchAsync(PushJob job, CancellationToken ct)
    {
        using var scope = scopes.CreateScope();
        var db = scope.ServiceProvider.GetRequiredService<GuardianDbContext>();
        var sender = scope.ServiceProvider.GetRequiredService<IPushSender>();

        var (tokens, message) = job switch
        {
            IncidentPushJob incident => await BuildIncidentAsync(db, incident.IncidentId, ct),
            FaceSamplePushJob sample => await BuildFaceSampleAsync(db, sample.SampleId, ct),
            _ => ([], null),
        };
        if (message is null || tokens.Count == 0)
            return;

        var invalid = await sender.SendAsync(tokens, message, ct);
        if (invalid.Count > 0)
        {
            await db.PushTokens.Where(t => invalid.Contains(t.Token)).ExecuteDeleteAsync(ct);
            logger.LogInformation("Usunięto {Count} nieważnych tokenów push", invalid.Count);
        }
    }

    /// <summary>Członkowie rodziny incydentu z włączonymi powiadomieniami — wszystkie ich telefony.</summary>
    private static async Task<(List<string>, PushMessage?)> BuildIncidentAsync(GuardianDbContext db, Guid incidentId, CancellationToken ct)
    {
        var incident = await db.Incidents.AsNoTracking()
            .Include(i => i.Camera).Include(i => i.Device)
            .FirstOrDefaultAsync(i => i.Id == incidentId, ct);
        if (incident is null)
            return ([], null);

        var tokens = await db.PushTokens
            .Where(t => db.FamilyMembers.Any(m => m.FamilyId == incident.FamilyId && m.UserId == t.UserId && m.NotificationsEnabled))
            .Select(t => t.Token)
            .ToListAsync(ct);

        var reason = incident.Reason == IncidentReason.UnknownFace ? "Obca osoba" : "Osoba bez widocznej twarzy";
        var camera = incident.Camera?.Name ?? "kamera";
        var station = incident.Device?.Name ?? "stacja";
        var time = TimeZoneInfo.ConvertTimeFromUtc(incident.StartedAt, TimeZoneInfo.Local);
        return (tokens, new PushMessage($"{reason} — {camera}", $"{station} · {time:HH:mm}", new Dictionary<string, string>
        {
            ["type"] = "incident",
            ["incidentId"] = incident.Id.ToString(),
            ["familyId"] = incident.FamilyId.ToString(),
        }));
    }

    /// <summary>Właściciel profilu twarzy dowiaduje się, że jego zdjęcie przyjęto albo odrzucono.</summary>
    private static async Task<(List<string>, PushMessage?)> BuildFaceSampleAsync(GuardianDbContext db, Guid sampleId, CancellationToken ct)
    {
        var sample = await db.FaceSamples.AsNoTracking().Include(s => s.Identity).FirstOrDefaultAsync(s => s.Id == sampleId, ct);
        if (sample?.Identity.UserId is not { } userId || sample.Status == FaceSampleStatus.Pending)
            return ([], null);

        var tokens = await db.PushTokens.Where(t => t.UserId == userId).Select(t => t.Token).ToListAsync(ct);
        var accepted = sample.Status == FaceSampleStatus.Accepted;
        var body = accepted
            ? "Stacja Guardian przetworzyła zdjęcie — będziesz rozpoznawany przez kamery."
            : $"Zdjęcie odrzucone: {sample.RejectionReason}. Zrób nowe zdjęcie.";
        return (tokens, new PushMessage(accepted ? "Zdjęcie twarzy przyjęte" : "Zdjęcie twarzy odrzucone", body,
            new Dictionary<string, string>
            {
                ["type"] = "face_sample",
                ["sampleId"] = sample.Id.ToString(),
                ["status"] = sample.Status.ToString(),
            }));
    }
}
