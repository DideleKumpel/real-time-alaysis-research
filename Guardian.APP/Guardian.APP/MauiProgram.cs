using CommunityToolkit.Maui;
using Guardian.APP.Core.Api;
using Guardian.APP.Core.Session;
using Guardian.APP.Services;
using Guardian.APP.ViewModels;
using Guardian.APP.Views;
using Microsoft.Extensions.Logging;

namespace Guardian.APP
{
    public static class MauiProgram
    {
        public static MauiApp CreateMauiApp()
        {
            var builder = MauiApp.CreateBuilder();
            builder
                .UseMauiApp<App>()
                // Odtwarzacz nagrań; bez usługi pierwszoplanowej (odtwarzanie w tle nie jest potrzebne).
                .UseMauiCommunityToolkitMediaElement(isAndroidForegroundServiceEnabled: false)
                .ConfigureFonts(fonts =>
                {
                    fonts.AddFont("OpenSans-Regular.ttf", "OpenSansRegular");
                    fonts.AddFont("OpenSans-Semibold.ttf", "OpenSansSemibold");
                    fonts.AddFont("MaterialIconsRound-Regular.otf", Icons.FontFamily);
                });
            RemoveFieldUnderlines();

            var services = builder.Services;

            // Sesja i API (Guardian.APP.Core): refresh token w SecureStorage, access token tylko w pamięci.
            services.AddSingleton<IServerSettings, PreferencesServerSettings>();
            services.AddSingleton<ITokenStore, SecureTokenStore>();
            services.AddSingleton<TokenState>();
            services.AddSingleton(sp => new AuthApi(new HttpClient { Timeout = TimeSpan.FromSeconds(15) }, sp.GetRequiredService<IServerSettings>()));
            services.AddSingleton<SessionService>();
            services.AddSingleton(sp =>
            {
                var handler = new AuthTokenHandler(sp.GetRequiredService<TokenState>(), sp.GetRequiredService<SessionService>())
                {
                    InnerHandler = new HttpClientHandler(),
                };
                // Wysyłka zdjęcia przez sieć komórkową może trwać dłużej niż zwykłe żądanie.
                return new GuardianApi(new HttpClient(handler) { Timeout = TimeSpan.FromSeconds(60) }, sp.GetRequiredService<IServerSettings>());
            });
            services.AddSingleton<FamilyState>();

            // Powiadomienia push: bez projektu Firebase (google-services.json) aplikacja działa bez nich.
#if FIREBASE
            services.AddSingleton<IPushTokenProvider, Platforms.Android.FirebaseTokenProvider>();
#else
            services.AddSingleton<IPushTokenProvider, NoPushTokenProvider>();
#endif
            services.AddSingleton(sp => new PushRegistration(sp.GetRequiredService<IPushTokenProvider>(), sp.GetRequiredService<GuardianApi>(),
                $"{DeviceInfo.Current.Manufacturer} {DeviceInfo.Current.Model}", AppInfo.Current.VersionString));
            services.AddSingleton<SessionCoordinator>();

            services.AddSingleton<IDialogs, ShellDialogs>();
            services.AddSingleton<ThemeService>();
#if ANDROID
            services.AddSingleton<IFacePhotoProcessor, Platforms.Android.FacePhotoProcessor>();
#endif

            // Ekrany (MVVM)
            services.AddTransient<StartupViewModel>();
            services.AddTransient<StartupPage>();
            services.AddTransient<LoginViewModel>();
            services.AddTransient<LoginPage>();
            services.AddTransient<RegisterViewModel>();
            services.AddTransient<RegisterPage>();
            services.AddTransient<ServerSettingsViewModel>();
            services.AddTransient<ServerSettingsPage>();
            services.AddTransient<IncidentsViewModel>();
            services.AddTransient<IncidentsPage>();
            services.AddTransient<IncidentDetailsViewModel>();
            services.AddTransient<IncidentDetailsPage>();
            services.AddTransient<MyFaceViewModel>();
            services.AddTransient<MyFacePage>();
            services.AddTransient<ProfileViewModel>();
            services.AddTransient<ProfilePage>();
            services.AddTransient<MembersViewModel>();
            services.AddTransient<MembersPage>();

#if DEBUG
            builder.Logging.AddDebug();
#endif

            return builder.Build();
        }

        /// <summary>
        /// Pola tekstowe na Androidzie mają własne podkreślenie; u nas obramowanie daje styl „Field” (Border),
        /// więc podkreślenie usuwamy.
        /// </summary>
        private static void RemoveFieldUnderlines()
        {
#if ANDROID
            var transparent = Android.Content.Res.ColorStateList.ValueOf(Android.Graphics.Color.Transparent);
            Microsoft.Maui.Handlers.EntryHandler.Mapper.AppendToMapping("NoUnderline", (h, _) => h.PlatformView.BackgroundTintList = transparent);
            Microsoft.Maui.Handlers.EditorHandler.Mapper.AppendToMapping("NoUnderline", (h, _) => h.PlatformView.BackgroundTintList = transparent);
            Microsoft.Maui.Handlers.PickerHandler.Mapper.AppendToMapping("NoUnderline", (h, _) => h.PlatformView.BackgroundTintList = transparent);
#endif
        }
    }
}
