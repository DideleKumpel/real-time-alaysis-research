using System;
using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace Guardian.API.Data.Migrations
{
    /// <inheritdoc />
    public partial class Stage3Changes : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropIndex(
                name: "ix_incident_reads_user_id",
                table: "incident_reads");

            migrationBuilder.AddColumn<string>(
                name: "app_version",
                table: "push_tokens",
                type: "character varying(32)",
                maxLength: 32,
                nullable: true);

            migrationBuilder.AddColumn<DateTime>(
                name: "created_at",
                table: "push_tokens",
                type: "timestamp with time zone",
                nullable: false,
                defaultValueSql: "now()");

            migrationBuilder.AddColumn<string>(
                name: "device_label",
                table: "push_tokens",
                type: "character varying(100)",
                maxLength: 100,
                nullable: true);

            migrationBuilder.CreateIndex(
                name: "ix_incident_reads_user_id_incident_id",
                table: "incident_reads",
                columns: new[] { "user_id", "incident_id" });
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropIndex(
                name: "ix_incident_reads_user_id_incident_id",
                table: "incident_reads");

            migrationBuilder.DropColumn(
                name: "app_version",
                table: "push_tokens");

            migrationBuilder.DropColumn(
                name: "created_at",
                table: "push_tokens");

            migrationBuilder.DropColumn(
                name: "device_label",
                table: "push_tokens");

            migrationBuilder.CreateIndex(
                name: "ix_incident_reads_user_id",
                table: "incident_reads",
                column: "user_id");
        }
    }
}
