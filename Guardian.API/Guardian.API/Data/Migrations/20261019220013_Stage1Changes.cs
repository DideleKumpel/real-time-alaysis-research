using System;
using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace Guardian.API.Data.Migrations
{
    /// <inheritdoc />
    public partial class Stage1Changes : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.AddColumn<Guid>(
                name: "consent_given_by_id",
                table: "face_identities",
                type: "uuid",
                nullable: true);

            migrationBuilder.AddColumn<DateTime>(
                name: "revoked_at",
                table: "devices",
                type: "timestamp with time zone",
                nullable: true);

            migrationBuilder.CreateIndex(
                name: "ix_face_identities_consent_given_by_id",
                table: "face_identities",
                column: "consent_given_by_id");

            migrationBuilder.AddForeignKey(
                name: "fk_face_identities_users_consent_given_by_id",
                table: "face_identities",
                column: "consent_given_by_id",
                principalTable: "users",
                principalColumn: "id",
                onDelete: ReferentialAction.SetNull);
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropForeignKey(
                name: "fk_face_identities_users_consent_given_by_id",
                table: "face_identities");

            migrationBuilder.DropIndex(
                name: "ix_face_identities_consent_given_by_id",
                table: "face_identities");

            migrationBuilder.DropColumn(
                name: "consent_given_by_id",
                table: "face_identities");

            migrationBuilder.DropColumn(
                name: "revoked_at",
                table: "devices");
        }
    }
}
