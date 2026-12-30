import "uplot/dist/uPlot.min.css";
import "./showcase/showcase.css";
import { mountForwardShowcase } from "./showcase/forwardShowcase";

function registerServiceWorker() {
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("../sw.js").catch(() => undefined);
  }
}

const app = document.getElementById("app");
if (!app) throw new Error("Missing #app");
document.title = "RheoFlag — Forward showcase";
mountForwardShowcase(app);
registerServiceWorker();
