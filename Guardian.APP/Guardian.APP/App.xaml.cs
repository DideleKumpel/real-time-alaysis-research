using Guardian.APP.Core.Session;
using Guardian.APP.Services;

namespace Guardian.APP
{
    public partial class App : Application
    {
        public App(SessionService session, ThemeService theme)
        {
            InitializeComponent();
            // Motyw zapamiętany w ustawieniach (domyślnie ciemny, jak aplikacja desktopowa).
            theme.Initialize(this);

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
