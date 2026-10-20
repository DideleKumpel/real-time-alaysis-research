using Guardian.API.Infrastructure.Auth;
using Guardian.API.Models.Dtos;
using Guardian.API.Services;
using Guardian.API.Infrastructure.Options;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.RateLimiting;
using Microsoft.AspNetCore.Mvc;

namespace Guardian.API.Controllers;

[ApiController]
[Route("api/v1/families")]
[Authorize]
[Tags("Rodziny")]
public sealed class FamiliesController(FamilyService families, InvitationService invitations) : ControllerBase
{
    /// <summary>Tworzy rodzinę; twórca zostaje właścicielem (Owner).</summary>
    [HttpPost]
    [ProducesResponseType<FamilyDto>(StatusCodes.Status201Created)]
    public async Task<ActionResult<FamilyDto>> Create(FamilyNameRequest request, CancellationToken ct) =>
        StatusCode(StatusCodes.Status201Created, await families.CreateAsync(User.GetUserId(), request, ct));

    /// <summary>Rodziny zalogowanego użytkownika z jego rolą.</summary>
    [HttpGet("mine")]
    public async Task<ActionResult<IReadOnlyList<FamilyDto>>> Mine(CancellationToken ct) =>
        Ok(await families.GetMineAsync(User.GetUserId(), ct));

    /// <summary>Szczegóły rodziny (Member).</summary>
    [HttpGet("{familyId:guid}")]
    public async Task<ActionResult<FamilyDetailsDto>> Get(Guid familyId, CancellationToken ct) =>
        Ok(await families.GetAsync(familyId, User.GetUserId(), ct));

    /// <summary>Zmiana nazwy (Admin).</summary>
    [HttpPatch("{familyId:guid}")]
    public async Task<ActionResult<FamilyDto>> Rename(Guid familyId, FamilyNameRequest request, CancellationToken ct) =>
        Ok(await families.RenameAsync(familyId, User.GetUserId(), request, ct));

    /// <summary>Usuwa rodzinę razem z plikami incydentów i profili rodzinnych (Owner).</summary>
    [HttpDelete("{familyId:guid}")]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> Delete(Guid familyId, CancellationToken ct)
    {
        await families.DeleteAsync(familyId, User.GetUserId(), ct);
        return NoContent();
    }

    /// <summary>Dołączenie do rodziny jednorazowym kodem zaproszenia.</summary>
    [HttpPost("join")]
    [EnableRateLimiting(RateLimitOptions.AuthPolicy)]
    public async Task<ActionResult<FamilyDto>> Join(JoinFamilyRequest request, CancellationToken ct) =>
        Ok(await invitations.JoinAsync(User.GetUserId(), request, ct));
}

[ApiController]
[Route("api/v1/families/{familyId:guid}/members")]
[Authorize]
[Tags("Rodziny")]
public sealed class MembersController(MemberService members) : ControllerBase
{
    /// <summary>Członkowie rodziny (Member).</summary>
    [HttpGet]
    public async Task<ActionResult<IReadOnlyList<MemberDto>>> List(Guid familyId, CancellationToken ct) =>
        Ok(await members.ListAsync(familyId, User.GetUserId(), ct));

    /// <summary>Administrator zakłada konto domownikowi (Admin; rolę Owner nadaje tylko Owner).</summary>
    [HttpPost]
    [ProducesResponseType<MemberDto>(StatusCodes.Status201Created)]
    public async Task<ActionResult<MemberDto>> Create(Guid familyId, CreateMemberRequest request, CancellationToken ct) =>
        StatusCode(StatusCodes.Status201Created, await members.CreateAsync(familyId, User.GetUserId(), request, ct));

    /// <summary>Własne ustawienia członkostwa (powiadomienia).</summary>
    [HttpPatch("me")]
    public async Task<ActionResult<MemberDto>> UpdateMe(Guid familyId, UpdateMyMembershipRequest request, CancellationToken ct) =>
        Ok(await members.UpdateMyMembershipAsync(familyId, User.GetUserId(), request, ct));

    /// <summary>Zmiana roli członka (Admin; zmiany dotyczące Ownera tylko Owner).</summary>
    [HttpPatch("{userId:guid}")]
    public async Task<ActionResult<MemberDto>> UpdateRole(Guid familyId, Guid userId, UpdateMemberRoleRequest request,
        CancellationToken ct) =>
        Ok(await members.UpdateRoleAsync(familyId, User.GetUserId(), userId, request, ct));

    /// <summary>Opuszczenie rodziny; ostatni Owner dostaje 409 <c>last_owner</c>.</summary>
    [HttpDelete("me")]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> Leave(Guid familyId, CancellationToken ct)
    {
        await members.LeaveAsync(familyId, User.GetUserId(), ct);
        return NoContent();
    }

    /// <summary>Usunięcie członka (Admin; Ownera usuwa tylko Owner).</summary>
    [HttpDelete("{userId:guid}")]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> Remove(Guid familyId, Guid userId, CancellationToken ct)
    {
        await members.RemoveAsync(familyId, User.GetUserId(), userId, ct);
        return NoContent();
    }
}

[ApiController]
[Route("api/v1/families/{familyId:guid}/invitations")]
[Authorize]
[Tags("Rodziny")]
public sealed class InvitationsController(InvitationService invitations) : ControllerBase
{
    /// <summary>Nowy jednorazowy kod zaproszenia (Admin).</summary>
    [HttpPost]
    [ProducesResponseType<InvitationDto>(StatusCodes.Status201Created)]
    public async Task<ActionResult<InvitationDto>> Create(Guid familyId, CreateInvitationRequest request, CancellationToken ct) =>
        StatusCode(StatusCodes.Status201Created, await invitations.CreateAsync(familyId, User.GetUserId(), request, ct));

    /// <summary>Aktywne zaproszenia: niewykorzystane i niewygasłe (Admin).</summary>
    [HttpGet]
    public async Task<ActionResult<IReadOnlyList<InvitationDto>>> List(Guid familyId, CancellationToken ct) =>
        Ok(await invitations.ListActiveAsync(familyId, User.GetUserId(), ct));

    [HttpDelete("{invitationId:guid}")]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> Revoke(Guid familyId, Guid invitationId, CancellationToken ct)
    {
        await invitations.RevokeAsync(familyId, User.GetUserId(), invitationId, ct);
        return NoContent();
    }
}
