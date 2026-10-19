using System.Net;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Enums;
using Guardian.API.Tests.Infrastructure;
using Microsoft.EntityFrameworkCore;

namespace Guardian.API.Tests;

public sealed class FamilyTests(ApiFactory factory) : ApiTestBase(factory)
{
    private Task<int> FaceDataVersionAsync(Guid familyId) =>
        WithDbAsync(db => db.Families.Where(f => f.Id == familyId).Select(f => f.FaceDataVersion).FirstAsync());

    [Fact]
    public async Task CreateFamily_CreatorIsOwner()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner, "Dom");

        var mine = await owner.Client.GetJsonAsync<List<FamilyDto>>("/api/v1/families/mine");
        var details = await owner.Client.GetJsonAsync<FamilyDetailsDto>($"/api/v1/families/{familyId}");

        Assert.Equal(FamilyRole.Owner, Assert.Single(mine).Role);
        Assert.Equal(1, details.MembersCount);
    }

    [Theory]
    [InlineData("")]
    [InlineData("/members")]
    [InlineData("/invitations")]
    [InlineData("/devices")]
    [InlineData("/face-identities")]
    public async Task Stranger_Gets404OnFamilyResources(string path)
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var stranger = await RegisterAsync();

        var response = await stranger.Client.GetAsync($"/api/v1/families/{familyId}{path}");

        await response.ShouldFail(HttpStatusCode.NotFound, "not_found");
    }

    [Fact]
    public async Task Rename_RequiresAdmin()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var member = await AddMemberAsync(owner, familyId);
        var admin = await AddMemberAsync(owner, familyId, FamilyRole.Admin);

        var byMember = await member.Client.PatchJsonAsync($"/api/v1/families/{familyId}", new { name = "Nowa" });
        var byAdmin = await admin.Client.PatchJsonAsync($"/api/v1/families/{familyId}", new { name = "Nowa" });

        await byMember.ShouldFail(HttpStatusCode.Forbidden, "insufficient_role");
        Assert.Equal("Nowa", (await byAdmin.ReadAsync<FamilyDto>()).Name);
    }

    [Fact]
    public async Task AdminCreatesMemberAccount_ExistingEmailReturns409()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var existing = await RegisterAsync();

        var created = await owner.Client.PostJsonAsync($"/api/v1/families/{familyId}/members",
            new { email = "kid@example.com", firstName = "Kuba", lastName = "K", password = Password, role = "Member" });
        var duplicate = await owner.Client.PostJsonAsync($"/api/v1/families/{familyId}/members",
            new { email = existing.Email, firstName = "X", lastName = "Y", password = Password, role = "Member" });

        var member = await created.ReadAsync<MemberDto>(HttpStatusCode.Created);
        Assert.Equal(FamilyRole.Member, member.Role);
        await duplicate.ShouldFail(HttpStatusCode.Conflict, "email_taken");
        var members = await owner.Client.GetJsonAsync<List<MemberDto>>($"/api/v1/families/{familyId}/members");
        Assert.Equal(2, members.Count);
    }

    [Fact]
    public async Task Admin_CannotCreateOwnerOrChangeOwner()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var admin = await AddMemberAsync(owner, familyId, FamilyRole.Admin);

        var createOwner = await admin.Client.PostJsonAsync($"/api/v1/families/{familyId}/members",
            new { email = "o@example.com", firstName = "O", lastName = "O", password = Password, role = "Owner" });
        var demoteOwner = await admin.Client.PatchJsonAsync($"/api/v1/families/{familyId}/members/{owner.Id}", new { role = "Member" });
        var removeOwner = await admin.Client.DeleteAsync($"/api/v1/families/{familyId}/members/{owner.Id}");

        await createOwner.ShouldFail(HttpStatusCode.Forbidden, "insufficient_role");
        await demoteOwner.ShouldFail(HttpStatusCode.Forbidden, "insufficient_role");
        await removeOwner.ShouldFail(HttpStatusCode.Forbidden, "insufficient_role");
    }

    [Fact]
    public async Task LastOwner_CannotLeaveOrBeDemoted()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);

        var leave = await owner.Client.DeleteAsync($"/api/v1/families/{familyId}/members/me");
        var demote = await owner.Client.PatchJsonAsync($"/api/v1/families/{familyId}/members/{owner.Id}", new { role = "Admin" });

        await leave.ShouldFail(HttpStatusCode.Conflict, "last_owner");
        await demote.ShouldFail(HttpStatusCode.Conflict, "last_owner");
    }

    [Fact]
    public async Task Owner_CanPromoteSecondOwner_ThenLeave()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var admin = await AddMemberAsync(owner, familyId, FamilyRole.Admin);

        await (await owner.Client.PatchJsonAsync($"/api/v1/families/{familyId}/members/{admin.Id}", new { role = "Owner" })).ShouldBe(HttpStatusCode.OK);
        var leave = await owner.Client.DeleteAsync($"/api/v1/families/{familyId}/members/me");

        await leave.ShouldBe(HttpStatusCode.NoContent);
        await (await owner.Client.GetAsync($"/api/v1/families/{familyId}")).ShouldBe(HttpStatusCode.NotFound);
    }

    [Fact]
    public async Task RemoveMember_BumpsFaceDataVersion()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var member = await AddMemberAsync(owner, familyId);
        var before = await FaceDataVersionAsync(familyId);

        await (await owner.Client.DeleteAsync($"/api/v1/families/{familyId}/members/{member.Id}")).ShouldBe(HttpStatusCode.NoContent);

        Assert.Equal(before + 1, await FaceDataVersionAsync(familyId));
        await (await member.Client.GetAsync($"/api/v1/families/{familyId}")).ShouldBe(HttpStatusCode.NotFound);
    }

    [Fact]
    public async Task MemberUpdatesOwnNotifications()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var member = await AddMemberAsync(owner, familyId);

        var updated = await (await member.Client.PatchJsonAsync($"/api/v1/families/{familyId}/members/me", new { notificationsEnabled = false }))
            .ReadAsync<MemberDto>();

        Assert.False(updated.NotificationsEnabled);
    }

    [Fact]
    public async Task Invitation_JoinOnce()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var invitation = await (await owner.Client.PostJsonAsync($"/api/v1/families/{familyId}/invitations", new { role = "Admin" }))
            .ReadAsync<InvitationDto>(HttpStatusCode.Created);
        var joiner = await RegisterAsync();
        var other = await RegisterAsync();
        var before = await FaceDataVersionAsync(familyId);

        var join = await joiner.Client.PostJsonAsync("/api/v1/families/join", new { code = invitation.Code.ToLowerInvariant() });
        var again = await joiner.Client.PostJsonAsync("/api/v1/families/join", new { code = invitation.Code });
        var second = await other.Client.PostJsonAsync("/api/v1/families/join", new { code = invitation.Code });

        Assert.Equal(8, invitation.Code.Length);
        Assert.Equal(FamilyRole.Admin, (await join.ReadAsync<FamilyDto>()).Role);
        await again.ShouldFail(HttpStatusCode.Gone, "invitation_expired");
        await second.ShouldFail(HttpStatusCode.Gone, "invitation_expired");
        Assert.Equal(before + 1, await FaceDataVersionAsync(familyId));
        Assert.Empty(await owner.Client.GetJsonAsync<List<InvitationDto>>($"/api/v1/families/{familyId}/invitations"));
    }

    [Fact]
    public async Task Invitation_ExistingMemberGets409()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var invitation = await (await owner.Client.PostJsonAsync($"/api/v1/families/{familyId}/invitations", new { role = "Member" }))
            .ReadAsync<InvitationDto>(HttpStatusCode.Created);

        var response = await owner.Client.PostJsonAsync("/api/v1/families/join", new { code = invitation.Code });

        await response.ShouldFail(HttpStatusCode.Conflict, "already_member");
    }

    [Fact]
    public async Task Invitation_Expired_Returns410()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var invitation = await (await owner.Client.PostJsonAsync($"/api/v1/families/{familyId}/invitations", new { role = "Member", expiresInDays = 1 }))
            .ReadAsync<InvitationDto>(HttpStatusCode.Created);
        await WithDbAsync(db => db.FamilyInvitations.Where(i => i.Id == invitation.Id)
            .ExecuteUpdateAsync(s => s.SetProperty(i => i.ExpiresAt, DateTime.UtcNow.AddMinutes(-1))));
        var joiner = await RegisterAsync();

        var response = await joiner.Client.PostJsonAsync("/api/v1/families/join", new { code = invitation.Code });

        await response.ShouldFail(HttpStatusCode.Gone, "invitation_expired");
    }

    [Fact]
    public async Task Invitation_ForOtherEmail_Returns404()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var invitation = await (await owner.Client.PostJsonAsync($"/api/v1/families/{familyId}/invitations", new { role = "Member", email = "kasia@example.com" }))
            .ReadAsync<InvitationDto>(HttpStatusCode.Created);
        var joiner = await RegisterAsync();

        var response = await joiner.Client.PostJsonAsync("/api/v1/families/join", new { code = invitation.Code });

        await response.ShouldFail(HttpStatusCode.NotFound, "not_found");
    }

    [Fact]
    public async Task Invitation_OwnerRoleNotAllowed_AndMemberCannotInvite()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var member = await AddMemberAsync(owner, familyId);

        var ownerRole = await owner.Client.PostJsonAsync($"/api/v1/families/{familyId}/invitations", new { role = "Owner" });
        var byMember = await member.Client.PostJsonAsync($"/api/v1/families/{familyId}/invitations", new { role = "Member" });

        await ownerRole.ShouldFail(HttpStatusCode.BadRequest, "validation_failed");
        await byMember.ShouldFail(HttpStatusCode.Forbidden, "insufficient_role");
    }

    [Fact]
    public async Task DeleteFamily_OnlyOwner_RemovesFiles()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var admin = await AddMemberAsync(owner, familyId, FamilyRole.Admin);
        var device = await PairDeviceAsync(owner, familyId);
        var incidentId = Guid.CreateVersion7();
        await (await device.Client.PostJsonAsync("/api/v1/devices/me/incidents", new
        {
            id = incidentId, reason = "NoFace", startedAt = DateTime.UtcNow.AddSeconds(-5), endedAt = DateTime.UtcNow, personsCount = 1,
        })).ShouldBe(HttpStatusCode.Created);
        var video = new ByteArrayContent([1, 2, 3]);
        video.Headers.ContentType = new("video/mp4");
        await (await device.Client.PutAsync($"/api/v1/devices/me/incidents/{incidentId}/video", video)).ShouldBe(HttpStatusCode.NoContent);

        await (await admin.Client.DeleteAsync($"/api/v1/families/{familyId}")).ShouldFail(HttpStatusCode.Forbidden, "insufficient_role");
        await (await owner.Client.DeleteAsync($"/api/v1/families/{familyId}")).ShouldBe(HttpStatusCode.NoContent);

        Assert.False(await WithDbAsync(db => db.Families.AnyAsync(f => f.Id == familyId)));
        Assert.False(await WithDbAsync(db => db.StoredFiles.AnyAsync()));
    }
}
