using System.Net;
using Guardian.API.Tests.Infrastructure;
using Microsoft.AspNetCore.Hosting;
using Microsoft.Extensions.Options;

namespace Guardian.API.Tests;

public sealed class FoundationTests(ApiFactory factory) : ApiTestBase(factory)
{
    [Fact]
    public async Task Health_ReturnsHealthy()
    {
        var response = await Anonymous().GetAsync("/health");

        await response.ShouldBe(HttpStatusCode.OK);
        Assert.Equal("Healthy", await response.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task UnknownRoute_ReturnsProblemWithCode()
    {
        var response = await Anonymous().GetAsync("/api/v1/does-not-exist");

        await response.ShouldFail(HttpStatusCode.NotFound, "not_found");
    }

    [Fact]
    public void MissingSigningKey_BlocksStartup()
    {
        using var broken = Factory.WithWebHostBuilder(b => b.UseSetting("Jwt:SigningKey", "too-short"));

        var error = Assert.Throws<OptionsValidationException>(() => broken.CreateClient());
        Assert.Contains("Jwt:SigningKey", error.Message);
    }
}
