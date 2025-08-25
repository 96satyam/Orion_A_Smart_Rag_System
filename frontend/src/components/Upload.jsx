// src/components/Upload.jsx
import React, { useState } from 'react';
import axios from 'axios';

export default function Upload() {
  const [file, setFile] = useState(null);
  const [message, setMessage] = useState('');
  const handleFileChange = (e) => { setFile(e.target.files[0]); };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!file) { setMessage('Please select a file first.'); return; }
    const formData = new FormData();
    formData.append('file', file);
    try {
      setMessage('Uploading...');
      const response = await axios.post('http://localhost:8000/upload/', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      setMessage(`Success! File '${response.data.filename}' uploaded.`);
    } catch (error) {
      console.error('Error uploading file:', error);
      setMessage('Upload failed. See console for details.');
    }
  };

  return (
    <div className="card">
      <h2>Add a New Document</h2>
      <form onSubmit={handleSubmit}>
        <input type="file" onChange={handleFileChange} className="form-input" />
        <button type="submit" className="btn btn-green">
          Upload Document
        </button>
      </form>
      {message && <p style={{marginTop: '0.5rem', textAlign: 'center'}}>{message}</p>}
    </div>
  );
}