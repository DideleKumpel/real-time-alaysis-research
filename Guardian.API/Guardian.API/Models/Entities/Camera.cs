namespace Guardian.API.Models.Entities;

public class Camera
{
    public Guid Id { get; set; } = Guid.CreateVersion7();
    public Guid DeviceId { get; set; }

    /// <summary>Identyfikator kamery w aplikacji desktopowej, np. "cam-1".</summary>
    public string LocalId { get; set; } = string.Empty;

    public string Name { get; set; } = string.Empty;
    public bool IsActive { get; set; } = true;

    public Device Device { get; set; } = null!;
}
