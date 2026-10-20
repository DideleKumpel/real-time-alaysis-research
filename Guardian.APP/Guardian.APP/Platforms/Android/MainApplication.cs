using Android.App;
using Android.Runtime;

namespace Guardian.APP
{
#if DEBUG
    // Wersja deweloperska łączy się z lokalnym API po http:// (emulator: 10.0.2.2, telefon: IP komputera).
    // Wydanie (Release) wymaga HTTPS.
    [Application(UsesCleartextTraffic = true)]
#else
    [Application]
#endif
    public class MainApplication : MauiApplication
    {
        public MainApplication(IntPtr handle, JniHandleOwnership ownership)
            : base(handle, ownership)
        {
        }

        protected override MauiApp CreateMauiApp() => MauiProgram.CreateMauiApp();
    }
}
