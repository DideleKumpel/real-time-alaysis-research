using System.Net;
using Guardian.API.Models.Dtos;
using Guardian.API.Tests.Infrastructure;

namespace Guardian.API.Tests;

public sealed class DeviceTests(ApiFactory factory) : ApiTestBase(factory)
{
    [Fact]
    public async Task Pair_ReturnsWorkingKey()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner, "Dom");
        var device = await PairDeviceAsync(owner, familyId, "Komputer salon");

        var me = await device.Client.GetJsonAsync<DeviceMeResponse>("/api/v1/devices/me");

        Assert.StartsWith("gdk_", device.Pairing.ApiKey);
        Assert.Equal(device.Id, me.DeviceId);
        Assert.Equal("Dom", me.Family.Name);
    }

    [Fact]
    public async Task Schemes_AreNotInterchangeable()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var device = await PairDeviceAsync(owner, familyId);

        var userOnDeviceEndpoint = await owner.Client.GetAsync("/api/v1/devices/me");
        var deviceOnUserEndpoint = await device.Client.GetAsync("/api/v1/me");
        var badKey = await WithDeviceKey("gdk_wrong").GetAsync("/api/v1/devices/me");

        await userOnDeviceEndpoint.ShouldFail(HttpStatusCode.Unauthorized, "invalid_device_key");
        await deviceOnUserEndpoint.ShouldFail(HttpStatusCode.Unauthorized, "unauthorized");
        await badKey.ShouldFail(HttpStatusCode.Unauthorized, "invalid_device_key");
    }

    [Fact]
    public async Task Member_CannotPair()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var member = await AddMemberAsync(owner, familyId);

        var response = await member.Client.PostJsonAsync($"/api/v1/families/{familyId}/devices", new { name = "X" });

        await response.ShouldFail(HttpStatusCode.Forbidden, "insufficient_role");
    }

    [Fact]
    public async Task Revoke_DisablesKey_KeepsDeviceOnList()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var device = await PairDeviceAsync(owner, familyId);

        await (await owner.Client.DeleteAsync($"/api/v1/families/{familyId}/devices/{device.Id}")).ShouldBe(HttpStatusCode.NoContent);

        await (await device.Client.GetAsync("/api/v1/devices/me")).ShouldFail(HttpStatusCode.Unauthorized, "invalid_device_key");
        var list = await owner.Client.GetJsonAsync<List<DeviceDto>>($"/api/v1/families/{familyId}/devices");
        Assert.NotNull(Assert.Single(list).RevokedAt);
    }

    [Fact]
    public async Task RotateKey_InvalidatesOldKey()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var device = await PairDeviceAsync(owner, familyId);

        var rotated = await (await owner.Client.PostAsync($"/api/v1/families/{familyId}/devices/{device.Id}/rotate-key", null))
            .ReadAsync<RotateKeyResponse>();

        await (await device.Client.GetAsync("/api/v1/devices/me")).ShouldBe(HttpStatusCode.Unauthorized);
        await (await WithDeviceKey(rotated.ApiKey).GetAsync("/api/v1/devices/me")).ShouldBe(HttpStatusCode.OK);
    }

    [Fact]
    public async Task OtherFamilyAdmin_CannotManageDevice()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var device = await PairDeviceAsync(owner, familyId);
        var otherOwner = await RegisterAsync();
        var otherFamilyId = await CreateFamilyAsync(otherOwner);

        var response = await otherOwner.Client.DeleteAsync($"/api/v1/families/{otherFamilyId}/devices/{device.Id}");

        await response.ShouldFail(HttpStatusCode.NotFound, "not_found");
    }

    [Fact]
    public async Task Heartbeat_MarksOnline()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var device = await PairDeviceAsync(owner, familyId);

        await (await device.Client.PutJsonAsync("/api/v1/devices/me/heartbeat", new { appVersion = "1.2.0" })).ShouldBe(HttpStatusCode.NoContent);

        var listed = Assert.Single(await owner.Client.GetJsonAsync<List<DeviceDto>>($"/api/v1/families/{familyId}/devices"));
        Assert.True(listed.IsOnline);
        Assert.Equal("1.2.0", listed.AppVersion);
    }

    [Fact]
    public async Task Settings_NullUntilSent_ThenRoundTrip()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var device = await PairDeviceAsync(owner, familyId);

        var empty = await device.Client.GetAsync("/api/v1/devices/me/settings");
        await empty.ShouldBe(HttpStatusCode.OK);
        Assert.Equal("null", await empty.Content.ReadAsStringAsync());

        var settings = new { sensitivity = 3, faceModel = "Facenet512", yoloModel = "best.pt", augmentation = true };
        await (await device.Client.PutJsonAsync("/api/v1/devices/me/settings", settings)).ShouldBe(HttpStatusCode.OK);
        var saved = await device.Client.GetJsonAsync<DeviceSettingsDto>("/api/v1/devices/me/settings");
        Assert.Equal(3, saved.Sensitivity);
        Assert.Equal("Facenet512", saved.FaceModel);

        var invalid = await device.Client.PutJsonAsync("/api/v1/devices/me/settings", settings with { sensitivity = 9 });
        await invalid.ShouldFail(HttpStatusCode.BadRequest, "validation_failed");
    }

    [Fact]
    public async Task Cameras_SyncDeactivatesMissing()
    {
        var owner = await RegisterAsync();
        var familyId = await CreateFamilyAsync(owner);
        var device = await PairDeviceAsync(owner, familyId);

        await (await device.Client.PutJsonAsync("/api/v1/devices/me/cameras", new
        {
            cameras = new[] { new { localId = "cam-1", name = "Wejście" }, new { localId = "cam-2", name = "Garaż" } },
        })).ShouldBe(HttpStatusCode.OK);
        var second = await (await device.Client.PutJsonAsync("/api/v1/devices/me/cameras", new
        {
            cameras = new[] { new { localId = "cam-1", name = "Drzwi" } },
        })).ReadAsync<List<CameraDto>>();

        Assert.Equal(2, second.Count);
        Assert.Equal(("Drzwi", true), second.Where(c => c.LocalId == "cam-1").Select(c => (c.Name, c.IsActive)).Single());
        Assert.False(second.Single(c => c.LocalId == "cam-2").IsActive);

        var duplicate = await device.Client.PutJsonAsync("/api/v1/devices/me/cameras", new
        {
            cameras = new[] { new { localId = "cam-1", name = "A" }, new { localId = "cam-1", name = "B" } },
        });
        await duplicate.ShouldFail(HttpStatusCode.BadRequest, "validation_failed");
    }
}
