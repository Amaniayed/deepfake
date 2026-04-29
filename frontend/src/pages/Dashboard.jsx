import { useState, useEffect } from "react";
import { BarChart, Bar, LineChart, Line, PieChart, Pie, Cell,
         XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend } from "recharts";
import { Shield, Mic, TrendingUp, AlertTriangle, CheckCircle, Clock, Cpu } from "lucide-react";
import { getStats, getHistory } from "../utils/api";

// ── Carte statistique ─────────────────────────────────────────────────────────

function StatCard({ icon: Icon, label, value, sub, color = "violet" }) {
  const colors = {
    violet: { bg: "bg-violet-600/15", border: "border-violet-500/25", icon: "text-violet-400" },
    cyan: { bg: "bg-cyan-600/15", border: "border-cyan-500/25", icon: "text-cyan-400" },
    emerald: { bg: "bg-emerald-600/15", border: "border-emerald-500/25", icon: "text-emerald-400" },
    rose: { bg: "bg-rose-600/15", border: "border-rose-500/25", icon: "text-rose-400" },
    amber: { bg: "bg-amber-600/15", border: "border-amber-500/25", icon: "text-amber-400" },
  };
  const c = colors[color];

  return (
    <div className={`bg-slate-900 border ${c.border} rounded-2xl p-5`}>
      <div className="flex items-start justify-between mb-3">
        <div className={`w-10 h-10 rounded-xl ${c.bg} border ${c.border} flex items-center justify-center`}>
          <Icon size={20} className={c.icon} />
        </div>
      </div>
      <p className="text-3xl font-bold text-white mb-1">{value}</p>
      <p className="text-slate-300 text-sm font-medium">{label}</p>
      {sub && <p className="text-slate-500 text-xs mt-0.5">{sub}</p>}
    </div>
  );
}

const PIE_COLORS = ["#10b981", "#ef4444"];

export default function Dashboard() {
  const [stats, setStats] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const load = async () => {
      try {
        const [s, h] = await Promise.all([getStats(), getHistory(20)]);
        setStats(s);
        setHistory(h);
      } catch (e) {
        // Mode demo si l'API n'est pas disponible
        setStats({
          total_analyses: 142,
          total_fakes_detected: 89,
          total_real_detected: 53,
          fake_percentage: 62.7,
          avg_confidence: 0.91,
          avg_processing_time: 0.34,
          total_generated: 38,
          model_accuracy: 0.943,
          model_name: "CNN-LSTM Detector v1.0",
        });
      } finally {
        setLoading(false);
      }
    };
    load();
  }, []);

  if (loading) {
    return (
      <div className="p-8 flex items-center justify-center h-full">
        <div className="text-slate-400">Chargement...</div>
      </div>
    );
  }

  // Données graphiques demo
  const trendData = [
    { day: "Lun", fakes: 12, reels: 5 },
    { day: "Mar", fakes: 19, reels: 8 },
    { day: "Mer", fakes: 9, reels: 12 },
    { day: "Jeu", fakes: 23, reels: 7 },
    { day: "Ven", fakes: 15, reels: 11 },
    { day: "Sam", fakes: 8, reels: 4 },
    { day: "Dim", fakes: 3, reels: 6 },
  ];

  const pieData = [
    { name: "Authentiques", value: stats?.total_real_detected || 0 },
    { name: "Deepfakes", value: stats?.total_fakes_detected || 0 },
  ];

  return (
    <div className="p-8 max-w-7xl mx-auto">
      {/* Header */}
      <div className="mb-8">
        <h1 className="text-2xl font-bold text-white mb-1">Tableau de bord</h1>
        <p className="text-slate-400">Vue d'ensemble du système de détection</p>
      </div>

      {/* Stats cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 mb-8">
        <StatCard
          icon={Shield}
          label="Analyses totales"
          value={stats?.total_analyses || 0}
          sub="Tous les audios analysés"
          color="violet"
        />
        <StatCard
          icon={AlertTriangle}
          label="Deepfakes détectés"
          value={stats?.total_fakes_detected || 0}
          sub={`${stats?.fake_percentage || 0}% du total`}
          color="rose"
        />
        <StatCard
          icon={CheckCircle}
          label="Audios authentiques"
          value={stats?.total_real_detected || 0}
          sub="Voix humaines réelles"
          color="emerald"
        />
        <StatCard
          icon={Mic}
          label="Deepfakes générés"
          value={stats?.total_generated || 0}
          sub="Via TTS / clone de voix"
          color="cyan"
        />
      </div>

      {/* Deuxième ligne */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 mb-8">
        <StatCard
          icon={Cpu}
          label="Précision modèle"
          value={`${((stats?.model_accuracy || 0) * 100).toFixed(1)}%`}
          sub={stats?.model_name}
          color="amber"
        />
        <StatCard
          icon={TrendingUp}
          label="Confiance moyenne"
          value={`${((stats?.avg_confidence || 0) * 100).toFixed(0)}%`}
          sub="Score de certitude"
          color="violet"
        />
        <StatCard
          icon={Clock}
          label="Temps moyen"
          value={`${stats?.avg_processing_time?.toFixed(2) || "0"}s`}
          sub="Par analyse"
          color="cyan"
        />
        <div className="bg-gradient-to-br from-violet-600/20 to-cyan-600/20 border border-violet-500/25 rounded-2xl p-5 flex items-center justify-center">
          <div className="text-center">
            <div className="text-2xl mb-1">🛡️</div>
            <p className="text-white text-sm font-medium">Système actif</p>
            <div className="flex items-center gap-1.5 justify-center mt-1">
              <div className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
              <span className="text-emerald-400 text-xs">CNN-LSTM v1.0</span>
            </div>
          </div>
        </div>
      </div>

      {/* Graphiques */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Tendance hebdomadaire */}
        <div className="lg:col-span-2 bg-slate-900 border border-slate-700/50 rounded-2xl p-6">
          <h3 className="text-white font-semibold mb-1">Tendance cette semaine</h3>
          <p className="text-slate-500 text-xs mb-4">Analyses par jour</p>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={trendData} barGap={4}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="day" tick={{ fill: "#94a3b8", fontSize: 12 }} axisLine={false} tickLine={false} />
              <YAxis tick={{ fill: "#94a3b8", fontSize: 12 }} axisLine={false} tickLine={false} />
              <Tooltip
                contentStyle={{ background: "#0f172a", border: "1px solid #334155", borderRadius: "12px" }}
                labelStyle={{ color: "#f8fafc" }}
              />
              <Bar dataKey="fakes" name="Deepfakes" fill="#ef4444" radius={[6, 6, 0, 0]} />
              <Bar dataKey="reels" name="Authentiques" fill="#10b981" radius={[6, 6, 0, 0]} />
              <Legend
                wrapperStyle={{ paddingTop: "12px" }}
                formatter={(v) => <span style={{ color: "#94a3b8", fontSize: "12px" }}>{v}</span>}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Répartition pie */}
        <div className="bg-slate-900 border border-slate-700/50 rounded-2xl p-6">
          <h3 className="text-white font-semibold mb-1">Répartition globale</h3>
          <p className="text-slate-500 text-xs mb-4">Total des analyses</p>
          <ResponsiveContainer width="100%" height={180}>
            <PieChart>
              <Pie
                data={pieData}
                cx="50%" cy="50%"
                innerRadius={55} outerRadius={80}
                paddingAngle={4}
                dataKey="value"
              >
                {pieData.map((_, i) => (
                  <Cell key={i} fill={PIE_COLORS[i]} />
                ))}
              </Pie>
              <Tooltip
                contentStyle={{ background: "#0f172a", border: "1px solid #334155", borderRadius: "12px" }}
              />
            </PieChart>
          </ResponsiveContainer>
          <div className="space-y-2 mt-2">
            {pieData.map((d, i) => (
              <div key={i} className="flex items-center justify-between text-sm">
                <div className="flex items-center gap-2">
                  <div className="w-3 h-3 rounded-full" style={{ background: PIE_COLORS[i] }} />
                  <span className="text-slate-400">{d.name}</span>
                </div>
                <span className="text-white font-medium">{d.value}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
