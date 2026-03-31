import React from 'react'
import { CheckCircle, XCircle, BarChart2 } from 'lucide-react'

function MetricBar({ label, value, threshold, color }) {
  const pct = Math.min(100, value * 100)
  const threshPct = threshold * 100
  const passed = value >= threshold

  return (
    <div className="mb-4">
      <div className="flex items-center justify-between mb-1.5">
        <span className="text-sm font-medium text-gray-700">{label}</span>
        <div className="flex items-center gap-2">
          <span className={`text-sm font-bold ${passed ? 'text-emerald-600' : 'text-red-500'}`}>
            {(value * 100).toFixed(1)}%
          </span>
          {passed ? (
            <CheckCircle size={14} className="text-emerald-500" />
          ) : (
            <XCircle size={14} className="text-red-400" />
          )}
        </div>
      </div>
      <div className="relative h-2.5 bg-gray-100 rounded-full overflow-hidden">
        <div
          className={`absolute inset-y-0 left-0 rounded-full transition-all duration-700 ${color}`}
          style={{ width: `${pct}%` }}
        />
        <div
          className="absolute inset-y-0 w-0.5 bg-gray-400"
          style={{ left: `${threshPct}%` }}
          title={`Threshold: ${threshPct}%`}
        />
      </div>
    </div>
  )
}

export default function EvalDashboard({ evalData }) {
  if (!evalData) {
    return (
      <div className="p-6 text-center text-gray-400 text-sm">
        <BarChart2 size={32} className="mx-auto mb-3 text-gray-300" />
        <p>Run the evaluation pipeline to see quality metrics.</p>
        <code className="block mt-2 text-xs font-mono bg-gray-50 px-3 py-2 rounded-lg">
          python -m app.evaluation.run_eval
        </code>
      </div>
    )
  }

  return (
    <div className="p-5">
      {/* Gate status */}
      <div className={`flex items-center gap-3 p-4 rounded-xl mb-5 ${
        evalData.gate_passed ? 'bg-emerald-50 border border-emerald-200' : 'bg-red-50 border border-red-200'
      }`}>
        {evalData.gate_passed ? (
          <CheckCircle size={24} className="text-emerald-500" />
        ) : (
          <XCircle size={24} className="text-red-500" />
        )}
        <div>
          <p className={`font-semibold text-sm ${evalData.gate_passed ? 'text-emerald-800' : 'text-red-800'}`}>
            CI Gate {evalData.gate_passed ? 'Passed' : 'Failed'}
          </p>
          <p className="text-xs text-gray-500 mt-0.5">
            {evalData.total_questions} questions · {(evalData.pass_rate * 100).toFixed(0)}% pass rate
          </p>
        </div>
      </div>

      {/* Metric bars */}
      <MetricBar
        label="Faithfulness"
        value={evalData.avg_faithfulness}
        threshold={0.85}
        color="bg-blue-500"
      />
      <MetricBar
        label="Relevance"
        value={evalData.avg_relevance}
        threshold={0.80}
        color="bg-violet-500"
      />
      <MetricBar
        label="Citation F1"
        value={evalData.avg_citation_f1}
        threshold={0.75}
        color="bg-amber-500"
      />
    </div>
  )
}