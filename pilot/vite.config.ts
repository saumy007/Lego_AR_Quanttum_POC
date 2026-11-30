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
    // The page is https; the Python detection server is plain http on the laptop. The browser calls /detect on
    // the page's own address and Vite forwards it, so there is no mixed-content block and no second certificate.
    proxy: { "/detect": "http://127.0.0.1:8000" },
  },
});
