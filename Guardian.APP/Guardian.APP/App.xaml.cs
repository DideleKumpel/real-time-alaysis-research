using Guardian.APP.Core.Session;

namespace Guardian.APP
{
    public partial class App : Application
    {
        public App(SessionService session)
        {
            InitializeComponent();
            // Jeden, ciemny motyw — jak aplikacja desktopowa (okna systemowe, np. dialogi, też będą ciemne).
            UserAppTheme = AppTheme.Dark;

            // Refresh token unieważniony (np. zmiana hasła na innym urządzeniu) — powrót do logowania.
            session.SessionExpired += (_, _) =>
                MainThread.BeginInvokeOnMainThread(async () => await Shell.Current.GoToAsync(Routes.Login));
        }

        protected override Window CreateWindow(IActivationState? activationState)
        {
            return new Window(new AppShell());
        }
    }
}
