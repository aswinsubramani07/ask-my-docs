import React, { useState, useRef } from 'react'
import { Upload, FileText, X, CheckCircle, Loader2, AlertCircle, Trash2 } from 'lucide-react'

export default function FileUpload({ onUploadComplete, uploadedFiles, onClear }) {
  const [dragOver, setDragOver] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState(null)
  const fileInputRef = useRef(null)

  const ALLOWED = ['.txt', '.md', '.text', '.rst']

  const handleFiles = async (fileList) => {
    setError(null)
    const files = Array.from(fileList)

    // Validate extensions
    const invalid = files.filter(f => {
      const ext = '.' + f.name.split('.').pop().toLowerCase()
      return !ALLOWED.includes(ext)
    })

    if (invalid.length > 0) {
      setError(`Unsupported file type: ${invalid.map(f => f.name).join(', ')}. Allowed: ${ALLOWED.join(', ')}`)
      return
    }

    setUploading(true)

    try {
      const formData = new FormData()
      files.forEach(f => formData.append('files', f))

      const res = await fetch('/api/upload', {
        method: 'POST',
        body: formData,
      })

      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: 'Upload failed' }))
        throw new Error(err.detail || `HTTP ${res.status}`)
      }

      const data = await res.json()
      onUploadComplete(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setUploading(false)
    }
  }

  const handleDrop = (e) => {
    e.preventDefault()
    setDragOver(false)
    handleFiles(e.dataTransfer.files)
  }

  const handleDragOver = (e) => {
    e.preventDefault()
    setDragOver(true)
  }

  const handleDragLeave = () => setDragOver(false)

  const handleClear = async () => {
    try {
      await fetch('/api/upload/clear', { method: 'DELETE' })
      onClear()
    } catch (err) {
      setError('Failed to clear documents')
    }
  }

  return (
    <div className="space-y-4">
      {/* Drop zone */}
      <div
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onClick={() => fileInputRef.current?.click()}
        className={`
          border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-all
          ${dragOver
            ? 'border-amber-400 bg-amber-50'
            : 'border-gray-300 bg-gray-50 hover:border-amber-300 hover:bg-amber-50/50'
          }
          ${uploading ? 'pointer-events-none opacity-60' : ''}
        `}
      >
        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept=".txt,.md,.text,.rst"
          onChange={(e) => handleFiles(e.target.files)}
          className="hidden"
        />

        {uploading ? (
          <div className="flex flex-col items-center gap-3">
            <Loader2 size={32} className="text-amber-500 animate-spin" />
            <p className="text-sm text-gray-600 font-medium">Processing documents...</p>
            <p className="text-xs text-gray-400">Chunking, embedding, and building search index</p>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-3">
            <div className="w-12 h-12 rounded-xl bg-amber-100 flex items-center justify-center">
              <Upload size={24} className="text-amber-600" />
            </div>
            <div>
              <p className="text-sm font-medium text-gray-700">
                Drop files here or <span className="text-amber-600 underline">browse</span>
              </p>
              <p className="text-xs text-gray-400 mt-1">
                Supports .txt, .md, .text, .rst files
              </p>
            </div>
          </div>
        )}
      </div>

      {/* Error message */}
      {error && (
        <div className="flex items-start gap-2 p-3 bg-red-50 border border-red-200 rounded-lg">
          <AlertCircle size={16} className="text-red-500 flex-shrink-0 mt-0.5" />
          <p className="text-sm text-red-700">{error}</p>
          <button onClick={() => setError(null)} className="ml-auto text-red-400 hover:text-red-600">
            <X size={14} />
          </button>
        </div>
      )}

      {/* Uploaded files list */}
      {uploadedFiles.length > 0 && (
        <div className="bg-white border border-gray-200 rounded-xl overflow-hidden">
          <div className="flex items-center justify-between px-4 py-3 border-b border-gray-100 bg-gray-50">
            <div className="flex items-center gap-2">
              <CheckCircle size={16} className="text-emerald-500" />
              <span className="text-sm font-medium text-gray-700">
                {uploadedFiles.length} document{uploadedFiles.length !== 1 ? 's' : ''} indexed
              </span>
            </div>
            <button
              onClick={handleClear}
              className="flex items-center gap-1 text-xs text-red-500 hover:text-red-700 transition-colors"
            >
              <Trash2 size={12} />
              Clear all
            </button>
          </div>
          <div className="divide-y divide-gray-50">
            {uploadedFiles.map((file, i) => (
              <div key={i} className="flex items-center gap-3 px-4 py-2.5">
                <FileText size={16} className="text-gray-400 flex-shrink-0" />
                <span className="text-sm text-gray-700 truncate">{file.filename}</span>
                <span className="text-xs text-gray-400 ml-auto flex-shrink-0">
                  {(file.size_bytes / 1024).toFixed(1)} KB
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}