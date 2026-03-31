import React, { useState, useRef, useEffect } from 'react'
import { Send, RotateCcw, Sparkles, Clock, BookOpen, Upload } from 'lucide-react'
import SourceCard from './SourceCard'

function TypingIndicator() {
  return (
    <div className="flex items-center gap-1 px-4 py-3">
      <div className="typing-dot w-2 h-2 bg-gray-400 rounded-full" />
      <div className="typing-dot w-2 h-2 bg-gray-400 rounded-full" />
      <div className="typing-dot w-2 h-2 bg-gray-400 rounded-full" />
    </div>
  )
}

function formatAnswer(text) {
  return text.replace(
    /\[([^\]]+?):([^\]]+?)\]/g,
    '<span class="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded text-xs font-mono bg-amber-100 text-amber-800 border border-amber-200 cursor-help" title="Source: $1 — $2">$1<span class="text-amber-400">:</span>$2</span>'
  )
}

function MessageBubble({ message }) {
  const isUser = message.role === 'user'

  return (
    <div className={`flex ${isUser ? 'justify-end' : 'justify-start'} mb-4`}>
      <div className={`max-w-[85%] ${isUser ? 'order-2' : 'order-1'}`}>
        {/* Bubble */}
        <div
          className={`rounded-2xl px-5 py-3.5 ${
            isUser
              ? 'bg-gray-900 text-white rounded-br-md'
              : message.error
              ? 'bg-red-50 text-red-800 border border-red-200 rounded-bl-md'
              : 'bg-white text-gray-800 border border-gray-200 shadow-sm rounded-bl-md'
          }`}
        >
          {isUser ? (
            <p className="text-sm leading-relaxed">{message.content}</p>
          ) : (
            <div
              className="text-sm leading-relaxed"
              dangerouslySetInnerHTML={{ __html: formatAnswer(message.content) }}
            />
          )}
        </div>

        {/* Metadata row */}
        {!isUser && !message.error && (
          <div className="flex items-center gap-3 mt-1.5 px-1">
            {message.latency_ms && (
              <span className="flex items-center gap-1 text-xs text-gray-400">
                <Clock size={10} />
                {message.latency_ms.toFixed(0)}ms
              </span>
            )}
            {message.citations?.length > 0 && (
              <span className="flex items-center gap-1 text-xs text-amber-500">
                <BookOpen size={10} />
                {message.citations.length} source{message.citations.length !== 1 ? 's' : ''}
              </span>
            )}
          </div>
        )}

        {/* Citations */}
        {!isUser && message.citations?.length > 0 && (
          <div className="mt-3 space-y-2">
            {message.citations.map((cite, i) => (
              <SourceCard key={`${cite.source_id}-${cite.chunk_id}`} citation={cite} index={i} />
            ))}
          </div>
        )}
      </div>
    </div>
  )
}

export default function ChatInterface({ messages, loading, onSend, onClear, indexReady }) {
  const [input, setInput] = useState('')
  const bottomRef = useRef(null)
  const inputRef = useRef(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  const handleSubmit = (e) => {
    e.preventDefault()
    const q = input.trim()
    if (!q || loading || !indexReady) return
    setInput('')
    onSend(q)
  }

  const suggestedQuestions = [
    "What are the main topics covered in the documents?",
    "Summarize the key points from the uploaded files.",
    "What policies or rules are mentioned?",
    "What are the most important details I should know?",
  ]

  return (
    <div className="flex flex-col h-full">
      {/* Messages area */}
      <div className="flex-1 overflow-y-auto px-6 py-4">
        {messages.length === 0 ? (
          <div className="flex flex-col items-center justify-center h-full text-center">
            {indexReady ? (
              <>
                <div className="w-16 h-16 rounded-2xl bg-gradient-to-br from-amber-400 to-orange-500 flex items-center justify-center mb-6 shadow-lg">
                  <Sparkles className="text-white" size={28} />
                </div>
                <h2 className="text-2xl font-bold text-gray-900 mb-2">Ask your documents</h2>
                <p className="text-gray-500 text-sm mb-8 max-w-md">
                  Your documents are indexed and ready. Every answer is grounded with verifiable citations.
                </p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 w-full max-w-lg">
                  {suggestedQuestions.map((q) => (
                    <button
                      key={q}
                      onClick={() => { setInput(q); inputRef.current?.focus() }}
                      className="text-left text-sm px-4 py-3 rounded-xl border border-gray-200 bg-white hover:border-amber-300 hover:bg-amber-50 transition-colors text-gray-600 hover:text-gray-800"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </>
            ) : (
              <>
                <div className="w-16 h-16 rounded-2xl bg-gray-200 flex items-center justify-center mb-6">
                  <Upload className="text-gray-400" size={28} />
                </div>
                <h2 className="text-2xl font-bold text-gray-400 mb-2">No documents uploaded</h2>
                <p className="text-gray-400 text-sm max-w-md">
                  Go to the Upload Docs tab to upload your files first. Once indexed, you can start asking questions here.
                </p>
              </>
            )}
          </div>
        ) : (
          <>
            {messages.map((msg, i) => (
              <MessageBubble key={i} message={msg} />
            ))}
            {loading && (
              <div className="flex justify-start mb-4">
                <div className="bg-white rounded-2xl rounded-bl-md border border-gray-200 shadow-sm">
                  <TypingIndicator />
                </div>
              </div>
            )}
            <div ref={bottomRef} />
          </>
        )}
      </div>

      {/* Input bar */}
      <div className="border-t border-gray-200 bg-white/80 backdrop-blur-sm px-6 py-4">
        <form onSubmit={handleSubmit} className="flex items-center gap-3">
          {messages.length > 0 && (
            <button
              type="button"
              onClick={onClear}
              className="flex-shrink-0 p-2.5 rounded-xl text-gray-400 hover:text-gray-600 hover:bg-gray-100 transition-colors"
              title="Clear conversation"
            >
              <RotateCcw size={18} />
            </button>
          )}
          <div className="flex-1 relative">
            <input
              ref={inputRef}
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={indexReady ? "Ask a question about your documents..." : "Upload documents first to start asking..."}
              disabled={loading || !indexReady}
              className="w-full px-5 py-3 rounded-xl border border-gray-200 bg-white text-gray-900 focus:outline-none focus:border-amber-400 focus:ring-2 focus:ring-amber-100 text-sm transition-all disabled:opacity-60 placeholder:text-gray-400"
            />
          </div>
          <button
            type="submit"
            disabled={loading || !input.trim() || !indexReady}
            className="flex-shrink-0 p-3 rounded-xl bg-gray-900 text-white hover:bg-gray-800 disabled:opacity-40 disabled:cursor-not-allowed transition-all shadow-sm"
          >
            <Send size={18} />
          </button>
        </form>
      </div>
    </div>
  )
}