using System.Security.Claims;

namespace Guardian.API.Infrastructure.Auth;

public static class ClaimsPrincipalExtensions
{
    public static Guid GetUserId(this ClaimsPrincipal user) => GetGuid(user, AuthConstants.UserIdClaim);
    public static Guid GetDeviceId(this ClaimsPrincipal user) => GetGuid(user, AuthConstants.DeviceIdClaim);
    public static Guid GetFamilyId(this ClaimsPrincipal user) => GetGuid(user, AuthConstants.FamilyIdClaim);

    private static Guid GetGuid(ClaimsPrincipal user, string claim) =>
        Guid.TryParse(user.FindFirstValue(claim), out var id)
            ? id
            : throw new InvalidOperationException($"Brak claimu {claim} — endpoint bez właściwej polityki autoryzacji.");
}
