import React, { useState } from 'react'
import { FileText, ChevronDown, ChevronUp, ExternalLink } from 'lucide-react'

export default function SourceCard({ citation, index }) {
  const [expanded, setExpanded] = useState(false)

  return (
    <div
      className="border border-amber-200 bg-amber-50/60 rounded-lg overflow-hidden transition-all duration-200 hover:border-amber-300"
    >
      <button
        onClick={() => setExpanded(!expanded)}
        className="w-full flex items-start gap-3 p-3 text-left"
      >
        <div className="flex-shrink-0 w-6 h-6 rounded-full bg-amber-400 text-white flex items-center justify-center text-xs font-bold mt-0.5">
          {index + 1}
        </div>
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2">
            <FileText size={14} className="text-amber-600 flex-shrink-0" />
            <span className="text-sm font-semibold text-amber-900 truncate">
              {citation.source_id}
            </span>
            <span className="text-xs text-amber-600 font-mono">
              {citation.chunk_id}
            </span>
          </div>
          {citation.relevance > 0 && (
            <div className="mt-1 flex items-center gap-2">
              <div className="h-1.5 w-20 bg-amber-200 rounded-full overflow-hidden">
                <div
                  className="h-full bg-amber-500 rounded-full"
                  style={{ width: `${Math.min(100, citation.relevance * 100)}%` }}
                />
              </div>
              <span className="text-xs text-amber-600">
                {(citation.relevance * 100).toFixed(0)}% relevant
              </span>
            </div>
          )}
        </div>
        <div className="flex-shrink-0 text-amber-400">
          {expanded ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
        </div>
      </button>

      {expanded && (
        <div className="px-3 pb-3 pt-0">
          <div className="ml-9 p-3 bg-white rounded border border-amber-100 text-sm text-gray-700 leading-relaxed font-mono text-xs">
            "{citation.quote}"
          </div>
        </div>
      )}
    </div>
  )
}