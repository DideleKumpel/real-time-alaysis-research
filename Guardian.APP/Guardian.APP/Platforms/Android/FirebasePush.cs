#if FIREBASE
// Firebase Messaging 25 oznacza tokeny rejestracyjne jako przestarzałe (przejście na identyfikatory instalacji, FID),
// ale to powiązanie .NET nie ma jeszcze zamiennika, a API serwera (FirebaseAdmin) również adresuje tokenami.
#pragma warning disable CS0618, CS0672
using Android.App;
using Android.Content;
using Android.Gms.Extensions;
using AndroidX.Core.App;
using CommunityToolkit.Mvvm.Messaging;
using Firebase.Messaging;
using Guardian.APP.Core.Session;
using Guardian.APP.ViewModels;

namespace Guardian.APP.Platforms.Android;

/// <summary>Token FCM tego telefonu (wymaga google-services.json z projektu Firebase).</summary>
public sealed class FirebaseTokenProvider : IPushTokenProvider
{
    public async Task<string?> GetTokenAsync()
    {
        try
        {
            var token = await FirebaseMessaging.Instance.GetToken().AsAsync<Java.Lang.String>();
            return token?.ToString();
        }
        catch (Exception)
        {
            return null; // brak usług Google Play (np. emulator bez Google APIs) — aplikacja działa bez powiadomień
        }
    }
}

/// <summary>
/// Odbiór wiadomości FCM. W tle powiadomienie pokazuje system (dane trafiają do MainActivity jako extras);
/// gdy aplikacja jest otwarta, pokazujemy je sami i odświeżamy listę zdarzeń.
/// </summary>
[Service(Exported = false)]
[IntentFilter(["com.google.firebase.MESSAGING_EVENT"])]
public sealed class GuardianMessagingService : FirebaseMessagingService
{
    public override void OnNewToken(string token)
    {
        base.OnNewToken(token);
        var services = IPlatformApplication.Current?.Services;
        var session = services?.GetService<SessionService>();
        if (session?.IsSignedIn == true)
            _ = services!.GetRequiredService<PushRegistration>().RegisterTokenAsync(token);
    }

    public override void OnMessageReceived(RemoteMessage message)
    {
        base.OnMessageReceived(message);
        var notification = message.GetNotification();
        if (notification is null)
            return;

        var intent = new Intent(this, typeof(MainActivity));
        intent.AddFlags(ActivityFlags.SingleTop | ActivityFlags.ClearTop);
        var data = message.Data ?? new Dictionary<string, string>();
        foreach (var (key, value) in data)
            intent.PutExtra(key, value);
        var pending = PendingIntent.GetActivity(this, message.MessageId?.GetHashCode() ?? 0, intent,
            PendingIntentFlags.Immutable | PendingIntentFlags.UpdateCurrent);

        var builder = new NotificationCompat.Builder(this, MainActivity.AlertsChannelId);
        builder.SetSmallIcon(Resource.Mipmap.appicon);
        builder.SetContentTitle(notification.Title);
        builder.SetContentText(notification.Body);
        builder.SetPriority(NotificationCompat.PriorityHigh);
        builder.SetAutoCancel(true);
        builder.SetContentIntent(pending);
        NotificationManagerCompat.From(this)?.Notify(message.MessageId?.GetHashCode() ?? 0, builder.Build());

        if (data.TryGetValue("type", out var type) && type == "incident")
            WeakReferenceMessenger.Default.Send(new IncidentsRefreshMessage());
    }
}
#pragma warning restore CS0618, CS0672
#endif
