using Guardian.API.Models.Dtos;
using Guardian.API.Models.Enums;
using Guardian.APP.Core.Api;

namespace Guardian.APP.Core.Session;

/// <summary>Rodziny zalogowanego użytkownika i jego role — wspólne dla ekranów (filtr zdarzeń, profil, uprawnienia).</summary>
public sealed class FamilyState(GuardianApi api)
{
    public IReadOnlyList<FamilyDto> Families { get; private set; } = [];

    public event EventHandler? Changed;

    public async Task<IReadOnlyList<FamilyDto>> RefreshAsync(CancellationToken ct = default)
    {
        Families = await api.GetFamiliesAsync(ct);
        Changed?.Invoke(this, EventArgs.Empty);
        return Families;
    }

    public void Clear()
    {
        Families = [];
        Changed?.Invoke(this, EventArgs.Empty);
    }

    /// <summary>Usuwanie zdarzeń i podobne operacje — tylko Admin/Owner rodziny.</summary>
    public bool IsAdmin(Guid familyId) =>
        Families.FirstOrDefault(f => f.Id == familyId)?.Role is FamilyRole.Owner or FamilyRole.Admin;

    public string NameOf(Guid familyId) => Families.FirstOrDefault(f => f.Id == familyId)?.Name ?? "";
}
