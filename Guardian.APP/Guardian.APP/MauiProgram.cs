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
                .ConfigureFonts(fonts =>
                {
                    fonts.AddFont("OpenSans-Regular.ttf", "OpenSansRegular");
                    fonts.AddFont("OpenSans-Semibold.ttf", "OpenSansSemibold");
                });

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
                return new GuardianApi(new HttpClient(handler) { Timeout = TimeSpan.FromSeconds(30) }, sp.GetRequiredService<IServerSettings>());
            });

            // Ekrany (MVVM)
            services.AddTransient<StartupViewModel>();
            services.AddTransient<StartupPage>();
            services.AddTransient<LoginViewModel>();
            services.AddTransient<LoginPage>();
            services.AddTransient<RegisterViewModel>();
            services.AddTransient<RegisterPage>();
            services.AddTransient<ServerSettingsViewModel>();
            services.AddTransient<ServerSettingsPage>();
            services.AddTransient<HomeViewModel>();
            services.AddTransient<HomePage>();

#if DEBUG
            builder.Logging.AddDebug();
#endif

            return builder.Build();
        }
    }
}
