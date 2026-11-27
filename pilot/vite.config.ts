import { defineConfig } from "vite";
import basicSsl from "@vitejs/plugin-basic-ssl";

// Why this file exists:
// - basicSsl(): serves the dev site over HTTPS with a self-signed certificate.
//   iPhone Safari only allows the camera (getUserMedia) on HTTPS pages.
// - server.host = true: listen on all network interfaces, so your iPhone can
//   reach the laptop by its LAN IP (not just localhost).
export default defineConfig({
  plugins: [basicSsl()],
  server: {
    host: true,
    port: 5173,
    strictPort: true,
  },
});
