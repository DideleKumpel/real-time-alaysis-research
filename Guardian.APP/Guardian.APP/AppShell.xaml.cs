using Guardian.APP.Views;

namespace Guardian.APP
{
    public partial class AppShell : Shell
    {
        public AppShell()
        {
            InitializeComponent();
            Routing.RegisterRoute(Routes.Register, typeof(RegisterPage));
            Routing.RegisterRoute(Routes.ServerSettings, typeof(ServerSettingsPage));
            Routing.RegisterRoute(Routes.IncidentDetails, typeof(IncidentDetailsPage));
            Routing.RegisterRoute(Routes.Members, typeof(MembersPage));
        }
    }
}
