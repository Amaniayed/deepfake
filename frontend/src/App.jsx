import { BrowserRouter, Routes, Route, NavLink } from "react-router-dom";
import { Toaster } from "react-hot-toast";
import { Shield, Mic, BarChart3, History, Zap } from "lucide-react";
import Dashboard from "./pages/Dashboard";
import Detector from "./pages/Detector";
import Generator from "./pages/Generator";
import HistoryPage from "./pages/HistoryPage";

const NAV_ITEMS = [
  { to: "/", icon: BarChart3, label: "Dashboard" },
  { to: "/detect", icon: Shield, label: "Détecteur" },
  { to: "/generate", icon: Mic, label: "Générateur" },
  { to: "/history", icon: History, label: "Historique" },
];

function Sidebar() {
  return (
    <aside className="w-64 bg-slate-900 border-r border-slate-700/50 flex flex-col">
      {/* Logo */}
      <div className="p-6 border-b border-slate-700/50">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-violet-500 to-cyan-500 flex items-center justify-center">
            <Zap size={18} className="text-white" />
          </div>
          <div>
            <h1 className="text-white font-bold text-sm tracking-wide">AudioGuard</h1>
            <p className="text-slate-400 text-xs">Deepfake Detector</p>
          </div>
        </div>
      </div>

      {/* Navigation */}
      <nav className="flex-1 p-4 space-y-1">
        {NAV_ITEMS.map(({ to, icon: Icon, label }) => (
          <NavLink
            key={to}
            to={to}
            end={to === "/"}
            className={({ isActive }) =>
              `flex items-center gap-3 px-4 py-3 rounded-xl text-sm font-medium transition-all duration-200 ${
                isActive
                  ? "bg-violet-600/20 text-violet-300 border border-violet-500/30"
                  : "text-slate-400 hover:text-white hover:bg-slate-800"
              }`
            }
          >
            <Icon size={18} />
            {label}
          </NavLink>
        ))}
      </nav>

      {/* Footer */}
      <div className="p-4 border-t border-slate-700/50">
        <div className="bg-slate-800 rounded-xl p-3">
          <p className="text-slate-400 text-xs">Modèle CNN-LSTM v1.0</p>
          <div className="flex items-center gap-2 mt-1">
            <div className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
            <span className="text-emerald-400 text-xs font-medium">En ligne</span>
          </div>
        </div>
      </div>
    </aside>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <div className="flex h-screen bg-slate-950 text-white overflow-hidden">
        <Sidebar />
        <main className="flex-1 overflow-auto">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/detect" element={<Detector />} />
            <Route path="/generate" element={<Generator />} />
            <Route path="/history" element={<HistoryPage />} />
          </Routes>
        </main>
        <Toaster
          position="top-right"
          toastOptions={{
            style: {
              background: "#1e293b",
              color: "#f8fafc",
              border: "1px solid #334155",
            },
          }}
        />
      </div>
    </BrowserRouter>
  );
}
