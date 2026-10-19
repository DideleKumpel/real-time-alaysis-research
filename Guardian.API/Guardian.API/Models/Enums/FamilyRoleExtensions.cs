namespace Guardian.API.Models.Enums;

public static class FamilyRoleExtensions
{
    /// <summary>Hierarchia ról: Owner &gt; Admin &gt; Member (niższa wartość enuma = wyższa rola).</summary>
    public static bool IsAtLeast(this FamilyRole role, FamilyRole minimum) => role <= minimum;
}
