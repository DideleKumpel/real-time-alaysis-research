using Android.App;
using Android.Content;
using Android.Content.PM;
using Android.OS;
using Guardian.APP.Services;

namespace Guardian.APP
{
    [Activity(Theme = "@style/Maui.SplashTheme", MainLauncher = true, LaunchMode = LaunchMode.SingleTop, ConfigurationChanges = ConfigChanges.ScreenSize | ConfigChanges.Orientation | ConfigChanges.UiMode | ConfigChanges.ScreenLayout | ConfigChanges.SmallestScreenSize | ConfigChanges.Density)]
    public class MainActivity : MauiAppCompatActivity
    {
        /// <summary>Ta sama nazwa co Push:AndroidChannelId w API — powiadomienia o zdarzeniach z wysokim priorytetem.</summary>
        public const string AlertsChannelId = "alerts";

        protected override void OnCreate(Bundle? savedInstanceState)
        {
            base.OnCreate(savedInstanceState);
            ThemeService.RefreshSystemBars();
            CreateAlertsChannel();
            ReadNotificationExtras(Intent);
        }

        /// <summary>Aplikacja już działała, a użytkownik dotknął powiadomienia.</summary>
        protected override void OnNewIntent(Intent? intent)
        {
            base.OnNewIntent(intent);
            ReadNotificationExtras(intent);
            if (PendingNavigation.IncidentId is not null && Shell.Current?.CurrentState.Location.OriginalString.Contains("main") == true)
                MainThread.BeginInvokeOnMainThread(async () => await PendingNavigation.OpenIfPendingAsync());
        }

        /// <summary>Powiadomienie FCM w tle trafia do zasobnika systemowego; jego dane (incidentId) wracają jako extras.</summary>
        private static void ReadNotificationExtras(Intent? intent)
        {
            var incidentId = intent?.GetStringExtra("incidentId");
            if (Guid.TryParse(incidentId, out var id))
                PendingNavigation.IncidentId = id;
        }

        private void CreateAlertsChannel()
        {
            if (Build.VERSION.SdkInt < BuildVersionCodes.O || GetSystemService(NotificationService) is not NotificationManager manager)
                return;
            var channel = new NotificationChannel(AlertsChannelId, "Zdarzenia", NotificationImportance.High)
            {
                Description = "Obca osoba lub osoba bez widocznej twarzy przed kamerą",
            };
            channel.EnableVibration(true);
            manager.CreateNotificationChannel(channel);
        }
    }
}
