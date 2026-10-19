namespace Guardian.API.Infrastructure.Auth;

public static class AuthConstants
{
    public const string DeviceScheme = "DeviceKey";
    public const string DevicePolicy = "Device";
    public const string DeviceKeyHeader = "X-Device-Key";
    public const string DeviceKeyPrefix = "gdk_";

    public const string UserIdClaim = "sub";
    public const string DeviceIdClaim = "device_id";
    public const string FamilyIdClaim = "family_id";
}
