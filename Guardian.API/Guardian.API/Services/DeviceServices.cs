using System.Text.Json;
using Guardian.API.Infrastructure.Auth;
using Guardian.API.Infrastructure.Errors;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Entities;
using Guardian.API.Models.Enums;
using Guardian.API.Repositories;

namespace Guardian.API.Services;

public sealed class DeviceService(
    FamilyAccessService access,
    DeviceRepository devices,
    UnitOfWork uow,
    TimeProvider time)
{
    /// <summary>Stacja jest „online”, jeśli wysłała heartbeat w tym oknie.</summary>
    public static readonly TimeSpan OnlineWindow = TimeSpan.FromMinutes(3);

    private DeviceDto ToDto(Device d) => new(d.Id, d.Name, d.LastSeenAt, d.AppVersion, d.RevokedAt,
        d.RevokedAt is null && d.LastSeenAt >= time.GetUtcNow().UtcDateTime - OnlineWindow, d.CreatedAt);

    private static (string Key, string Hash) NewApiKey()
    {
        var key = AuthConstants.DeviceKeyPrefix + SecretHasher.RandomToken(32);
        return (key, SecretHasher.Sha256Hex(key));
    }

    // ---- zarządzanie przez administratora (JWT) ----

    public async Task<PairDeviceResponse> PairAsync(Guid familyId, Guid actorId, DeviceNameRequest request, CancellationToken ct)
    {
        await access.RequireMemberAsync(familyId, actorId, FamilyRole.Admin, ct);
        var (key, hash) = NewApiKey();
        var device = new Device { FamilyId = familyId, Name = Guard.Name(request.Name, "name"), ApiKeyHash = hash };
        devices.Add(device);
        await uow.SaveChangesAsync(ct);
        return new PairDeviceResponse(device.Id, familyId, device.Name, key);
    }

    public async Task<IReadOnlyList<DeviceDto>> ListAsync(Guid familyId, Guid actorId, CancellationToken ct)
    {
        await access.RequireMemberAsync(familyId, actorId, FamilyRole.Admin, ct);
        var list = await devices.ListForFamilyAsync(familyId, ct);
        return list.Select(ToDto).ToList();
    }

    public async Task<DeviceDto> RenameAsync(Guid familyId, Guid actorId, Guid deviceId, DeviceNameRequest request, CancellationToken ct)
    {
        await access.RequireMemberAsync(familyId, actorId, FamilyRole.Admin, ct);
        var device = await devices.FindAsync(familyId, deviceId, ct) ?? throw new NotFoundException();
        device.Name = Guard.Name(request.Name, "name");
        await uow.SaveChangesAsync(ct);
        return ToDto(device);
    }

    /// <summary>Odłączenie: klucz przestaje działać, historia zdarzeń zostaje. Idempotentne.</summary>
    public async Task RevokeAsync(Guid familyId, Guid actorId, Guid deviceId, CancellationToken ct)
    {
        await access.RequireMemberAsync(familyId, actorId, FamilyRole.Admin, ct);
        var device = await devices.FindAsync(familyId, deviceId, ct) ?? throw new NotFoundException();
        device.RevokedAt ??= time.GetUtcNow().UtcDateTime;
        await uow.SaveChangesAsync(ct);
    }

    /// <summary>Nowy klucz (np. po kradzieży komputera); stary przestaje działać od razu.</summary>
    public async Task<RotateKeyResponse> RotateKeyAsync(Guid familyId, Guid actorId, Guid deviceId, CancellationToken ct)
    {
        await access.RequireMemberAsync(familyId, actorId, FamilyRole.Admin, ct);
        var device = await devices.FindAsync(familyId, deviceId, ct);
        if (device is null || device.RevokedAt is not null)
            throw new NotFoundException();
        var (key, hash) = NewApiKey();
        device.ApiKeyHash = hash;
        await uow.SaveChangesAsync(ct);
        return new RotateKeyResponse(key);
    }

    // ---- stacja (klucz urządzenia) ----

    public async Task<DeviceMeResponse> GetSelfAsync(Guid deviceId, CancellationToken ct)
    {
        var device = await devices.FindWithFamilyAsync(deviceId, ct) ?? throw new NotFoundException();
        return new DeviceMeResponse(device.Id, device.Name, new FamilyRefDto(device.Family.Id, device.Family.Name),
            device.Family.FaceDataVersion);
    }

    public async Task HeartbeatAsync(Guid familyId, Guid deviceId, HeartbeatRequest request, CancellationToken ct)
    {
        var device = await devices.FindAsync(familyId, deviceId, ct) ?? throw new NotFoundException();
        device.LastSeenAt = time.GetUtcNow().UtcDateTime;
        device.AppVersion = string.IsNullOrWhiteSpace(request.AppVersion) ? device.AppVersion : request.AppVersion.Trim();
        await uow.SaveChangesAsync(ct);
    }

    public async Task<DeviceSettingsDto?> GetSettingsAsync(Guid familyId, Guid deviceId, CancellationToken ct)
    {
        var device = await devices.FindAsync(familyId, deviceId, ct) ?? throw new NotFoundException();
        return device.Settings is null ? null : JsonSerializer.Deserialize<DeviceSettingsDto>(device.Settings, JsonSerializerOptions.Web);
    }

    public async Task<DeviceSettingsDto> PutSettingsAsync(Guid familyId, Guid deviceId, DeviceSettingsDto settings, CancellationToken ct)
    {
        var device = await devices.FindAsync(familyId, deviceId, ct) ?? throw new NotFoundException();
        settings = settings with { FaceModel = Guard.Name(settings.FaceModel, "faceModel", 64), YoloModel = Guard.Name(settings.YoloModel, "yoloModel", 64) };
        device.Settings = JsonSerializer.Serialize(settings, JsonSerializerOptions.Web);
        await uow.SaveChangesAsync(ct);
        return settings;
    }
}

public sealed class CameraService(CameraRepository cameras, UnitOfWork uow)
{
    private static CameraDto ToDto(Camera c) => new(c.Id, c.LocalId, c.Name, c.IsActive);

    /// <summary>
    /// Pełna lista kamer stacji: upsert po <c>localId</c>; kamer, których nie ma na liście, nie usuwamy
    /// (odnoszą się do nich zdarzenia), tylko oznaczamy jako nieaktywne.
    /// </summary>
    public async Task<IReadOnlyList<CameraDto>> SyncAsync(Guid deviceId, SyncCamerasRequest request, CancellationToken ct)
    {
        var items = request.Cameras
            .Select((c, i) => (LocalId: Guard.Name(c.LocalId, $"cameras[{i}].localId", 64), Name: Guard.Name(c.Name, $"cameras[{i}].name")))
            .ToList();
        if (items.Select(c => c.LocalId).Distinct(StringComparer.Ordinal).Count() != items.Count)
            throw new ValidationException("cameras", "Powtórzony localId kamery.");

        var existing = (await cameras.ListForDeviceAsync(deviceId, ct)).ToDictionary(c => c.LocalId, StringComparer.Ordinal);
        foreach (var (localId, name) in items)
        {
            if (existing.Remove(localId, out var camera))
            {
                camera.Name = name;
                camera.IsActive = true;
            }
            else
            {
                cameras.Add(new Camera { DeviceId = deviceId, LocalId = localId, Name = name });
            }
        }
        foreach (var missing in existing.Values)
            missing.IsActive = false;

        await uow.SaveChangesAsync(ct);
        var all = await cameras.ListForDeviceAsync(deviceId, ct);
        return all.Select(ToDto).ToList();
    }
}
