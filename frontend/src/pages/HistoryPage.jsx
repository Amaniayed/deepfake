import { useState, useEffect } from 'react'
import { History, AlertTriangle, CheckCircle, Clock, RefreshCw } from 'lucide-react'
import { getHistory } from '../utils/api'

function Badge({ isFake }) {
  return (
    <span className={`
      inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium
      ${isFake
        ? 'bg-red-500/15 text-red-400 border border-red-500/25'
        : 'bg-emerald-500/15 text-emerald-400 border border-emerald-500/25'
      }
    `}>
      {isFake
        ? <><AlertTriangle size={11} /> Deepfake</>
        : <><CheckCircle size={11} /> Authentique</>
      }
    </span>
  )
}

function ConfidenceBar({ value }) {
  const pct = Math.round(value * 100)
  const color = pct > 80 ? 'bg-violet-500' : pct > 60 ? 'bg-amber-500' : 'bg-slate-500'
  return (
    <div className="flex items-center gap-2">
      <div className="flex-1 h-1.5 bg-slate-800 rounded-full overflow-hidden">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${pct}%` }} />
      </div>
      <span className="text-slate-400 text-xs font-mono w-10 text-right">{pct}%</span>
    </div>
  )
}

export default function HistoryPage() {
  const [records, setRecords] = useState([])
  const [loading, setLoading] = useState(true)
  const [page, setPage] = useState(0)

  const load = async () => {
    setLoading(true)
    try {
      const data = await getHistory(20, page * 20)
      setRecords(data)
    } catch (e) {
      // Demo data si API pas disponible
      setRecords([
        { id: 1, audio_id: 'abc', filename: 'test_audio.wav', is_fake: true, confidence: 0.94, fake_score: 0.94, real_score: 0.06, duration: 3.2, processing_time: 0.31, created_at: new Date().toISOString() },
        { id: 2, audio_id: 'def', filename: 'voice_sample.mp3', is_fake: false, confidence: 0.88, fake_score: 0.12, real_score: 0.88, duration: 5.1, processing_time: 0.28, created_at: new Date().toISOString() },
        { id: 3, audio_id: 'ghi', filename: 'recording.wav', is_fake: true, confidence: 0.97, fake_score: 0.97, real_score: 0.03, duration: 2.8, processing_time: 0.25, created_at: new Date().toISOString() },
      ])
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { load() }, [page])

  return (
    <div className="p-8 max-w-6xl mx-auto">
      {/* Header */}
      <div className="flex items-center justify-between mb-8">
        <div>
          <div className="flex items-center gap-3 mb-2">
            <div className="w-10 h-10 rounded-xl bg-amber-600/20 border border-amber-500/30 flex items-center justify-center">
              <History size={20} className="text-amber-400" />
            </div>
            <h1 className="text-2xl font-bold text-white">Historique</h1>
          </div>
          <p className="text-slate-400">Toutes les analyses effectuées</p>
        </div>
        <button
          onClick={load}
          className="flex items-center gap-2 px-4 py-2 bg-slate-800 hover:bg-slate-700 
                     border border-slate-600 rounded-xl text-slate-300 text-sm transition-colors"
        >
          <RefreshCw size={15} className={loading ? 'animate-spin' : ''} />
          Actualiser
        </button>
      </div>

      {/* Table */}
      <div className="bg-slate-900 border border-slate-700/50 rounded-2xl overflow-hidden">
        {/* Header table */}
        <div className="grid grid-cols-6 gap-4 px-6 py-3 border-b border-slate-700/50 bg-slate-800/50">
          <span className="text-slate-400 text-xs font-medium col-span-2">Fichier</span>
          <span className="text-slate-400 text-xs font-medium">Résultat</span>
          <span className="text-slate-400 text-xs font-medium">Confiance</span>
          <span className="text-slate-400 text-xs font-medium">Durée</span>
          <span className="text-slate-400 text-xs font-medium">Date</span>
        </div>

        {/* Rows */}
        {loading ? (
          <div className="flex items-center justify-center py-16">
            <div className="text-slate-500">Chargement...</div>
          </div>
        ) : records.length === 0 ? (
          <div className="flex flex-col items-center justify-center py-16">
            <History size={40} className="text-slate-700 mb-3" />
            <p className="text-slate-500">Aucune analyse effectuée</p>
            <p className="text-slate-600 text-sm mt-1">Allez dans Détecteur pour analyser un audio</p>
          </div>
        ) : (
          records.map((record, i) => (
            <div
              key={record.id || i}
              className="grid grid-cols-6 gap-4 px-6 py-4 border-b border-slate-800 
                         hover:bg-slate-800/30 transition-colors"
            >
              {/* Filename */}
              <div className="col-span-2 flex items-center gap-2 min-w-0">
                <div className="w-7 h-7 rounded-lg bg-slate-800 flex items-center justify-center flex-shrink-0">
                  <span className="text-xs">🎵</span>
                </div>
                <span className="text-white text-sm truncate">{record.filename}</span>
              </div>

              {/* Badge */}
              <div className="flex items-center">
                <Badge isFake={record.is_fake} />
              </div>

              {/* Confidence */}
              <div className="flex items-center">
                <div className="w-full">
                  <ConfidenceBar value={record.confidence} />
                </div>
              </div>

              {/* Duration */}
              <div className="flex items-center gap-1.5">
                <Clock size={13} className="text-slate-500" />
                <span className="text-slate-400 text-sm">
                  {record.duration?.toFixed(1)}s
                </span>
              </div>

              {/* Date */}
              <div className="flex items-center">
                <span className="text-slate-500 text-xs">
                  {record.created_at
                    ? new Date(record.created_at).toLocaleDateString('fr-FR', {
                        day: '2-digit', month: '2-digit',
                        hour: '2-digit', minute: '2-digit'
                      })
                    : '—'
                  }
                </span>
              </div>
            </div>
          ))
        )}
      </div>

      {/* Pagination */}
      <div className="flex items-center justify-between mt-4">
        <button
          onClick={() => setPage(p => Math.max(0, p - 1))}
          disabled={page === 0}
          className="px-4 py-2 bg-slate-800 border border-slate-700 rounded-xl text-slate-400 
                     text-sm disabled:opacity-40 hover:bg-slate-700 transition-colors"
        >
          ← Précédent
        </button>
        <span className="text-slate-500 text-sm">Page {page + 1}</span>
        <button
          onClick={() => setPage(p => p + 1)}
          disabled={records.length < 20}
          className="px-4 py-2 bg-slate-800 border border-slate-700 rounded-xl text-slate-400 
                     text-sm disabled:opacity-40 hover:bg-slate-700 transition-colors"
        >
          Suivant →
        </button>
      </div>
    </div>
  )
}
