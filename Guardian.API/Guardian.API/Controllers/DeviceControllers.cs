using Guardian.API.Infrastructure.Auth;
using Guardian.API.Models.Dtos;
using Guardian.API.Services;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;

namespace Guardian.API.Controllers;

/// <summary>Parowanie i zarządzanie stacjami przez administratora rodziny.</summary>
[ApiController]
[Route("api/v1/families/{familyId:guid}/devices")]
[Authorize]
[Tags("Stacje")]
public sealed class FamilyDevicesController(DeviceService devices) : ControllerBase
{
    /// <summary>Parowanie stacji; <c>apiKey</c> jest pokazywany tylko w tej odpowiedzi (Admin).</summary>
    [HttpPost]
    [ProducesResponseType<PairDeviceResponse>(StatusCodes.Status201Created)]
    public async Task<ActionResult<PairDeviceResponse>> Pair(Guid familyId, DeviceNameRequest request, CancellationToken ct) =>
        StatusCode(StatusCodes.Status201Created, await devices.PairAsync(familyId, User.GetUserId(), request, ct));

    [HttpGet]
    public async Task<ActionResult<IReadOnlyList<DeviceDto>>> List(Guid familyId, CancellationToken ct) =>
        Ok(await devices.ListAsync(familyId, User.GetUserId(), ct));

    [HttpPatch("{deviceId:guid}")]
    public async Task<ActionResult<DeviceDto>> Rename(Guid familyId, Guid deviceId, DeviceNameRequest request, CancellationToken ct) =>
        Ok(await devices.RenameAsync(familyId, User.GetUserId(), deviceId, request, ct));

    /// <summary>Odłączenie stacji: klucz przestaje działać, historia zdarzeń zostaje.</summary>
    [HttpDelete("{deviceId:guid}")]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> Revoke(Guid familyId, Guid deviceId, CancellationToken ct)
    {
        await devices.RevokeAsync(familyId, User.GetUserId(), deviceId, ct);
        return NoContent();
    }

    /// <summary>Nowy klucz stacji; stary przestaje działać od razu.</summary>
    [HttpPost("{deviceId:guid}/rotate-key")]
    public async Task<ActionResult<RotateKeyResponse>> RotateKey(Guid familyId, Guid deviceId, CancellationToken ct) =>
        Ok(await devices.RotateKeyAsync(familyId, User.GetUserId(), deviceId, ct));
}

/// <summary>Endpointy stacji uwierzytelnianej nagłówkiem <c>X-Device-Key</c>.</summary>
[ApiController]
[Route("api/v1/devices/me")]
[Authorize(Policy = AuthConstants.DevicePolicy)]
[Tags("Stacja")]
public sealed class DeviceSelfController(DeviceService devices, CameraService cameras) : ControllerBase
{
    /// <summary>Sprawdzenie klucza po starcie desktopu.</summary>
    [HttpGet]
    public async Task<ActionResult<DeviceMeResponse>> Get(CancellationToken ct) =>
        Ok(await devices.GetSelfAsync(User.GetDeviceId(), ct));

    /// <summary>Sygnał „żyję” (co 60 s).</summary>
    [HttpPut("heartbeat")]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> Heartbeat(HeartbeatRequest request, CancellationToken ct)
    {
        await devices.HeartbeatAsync(User.GetFamilyId(), User.GetDeviceId(), request, ct);
        return NoContent();
    }

    /// <summary>Ustawienia AI stacji (<c>null</c>, jeśli nigdy nie wysłano).</summary>
    [HttpGet("settings")]
    public async Task<ActionResult<DeviceSettingsDto?>> GetSettings(CancellationToken ct) =>
        Ok(await devices.GetSettingsAsync(User.GetFamilyId(), User.GetDeviceId(), ct));

    [HttpPut("settings")]
    public async Task<ActionResult<DeviceSettingsDto>> PutSettings(DeviceSettingsDto request, CancellationToken ct) =>
        Ok(await devices.PutSettingsAsync(User.GetFamilyId(), User.GetDeviceId(), request, ct));

    /// <summary>Pełna lista kamer stacji; brakujące są oznaczane jako nieaktywne.</summary>
    [HttpPut("cameras")]
    public async Task<ActionResult<IReadOnlyList<CameraDto>>> PutCameras(SyncCamerasRequest request, CancellationToken ct) =>
        Ok(await cameras.SyncAsync(User.GetDeviceId(), request, ct));
}
