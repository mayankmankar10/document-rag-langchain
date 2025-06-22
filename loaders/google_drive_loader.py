"""Loader for fetching files from Google Drive and processing them with master_loaders."""

import io
import os
import json
import tempfile
from pathlib import Path
from typing import List

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload

from langchain_core.documents import Document
from .master_loaders import load_file

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

class GoogleDriveMasterLoader:
    """Recursively fetch files from a Google Drive folder and load them."""

    def __init__(self, folder_id: str, credentials_path: str = "credentials.json", token_path: str = "token.json"):
        self.folder_id = folder_id
        creds = None
        if os.path.exists(token_path):
            creds = Credentials.from_authorized_user_file(token_path, SCOPES)
        # If there are no (valid) credentials available, let the user log in.
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(
                    credentials_path, SCOPES
                )
                creds = flow.run_local_server(port=0)
            # Save the credentials for the next run
            with open(token_path, "w") as token:
                token.write(creds.to_json())
        self.service = build("drive", "v3", credentials=creds)

    def _list_files(self, folder_id: str) -> List[dict]:
        """Yield file metadata for all files in the folder (recursively)."""
        query = f"'{folder_id}' in parents and trashed=false"
        page_token = None
        files = []
        while True:
            response = (
                self.service.files()
                .list(q=query, fields="nextPageToken, files(id, name, mimeType)", pageToken=page_token)
                .execute()
            )
            files.extend(response.get("files", []))
            page_token = response.get("nextPageToken")
            if not page_token:
                break
        result = []
        for f in files:
            if f["mimeType"] == "application/vnd.google-apps.folder":
                result.extend(self._list_files(f["id"]))
            else:
                result.append(f)
        return result

    def _download_file(self, file_info: dict) -> str:
        """Download a Drive file and return the local path."""
        mime = file_info["mimeType"]
        file_id = file_info["id"]
        name = file_info["name"]

        # Handle Google Docs types via export
        if mime == "application/vnd.google-apps.document":
            request = self.service.files().export_media(
                fileId=file_id,
                mimeType="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
            suffix = ".docx"
        elif mime == "application/vnd.google-apps.spreadsheet":
            request = self.service.files().export_media(
                fileId=file_id,
                mimeType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
            suffix = ".xlsx"
        elif mime == "application/vnd.google-apps.presentation":
            request = self.service.files().export_media(
                fileId=file_id,
                mimeType="application/vnd.openxmlformats-officedocument.presentationml.presentation",
            )
            suffix = ".pptx"
        else:
            request = self.service.files().get_media(fileId=file_id)
            _, suffix = os.path.splitext(name)

        fh = io.BytesIO()
        downloader = MediaIoBaseDownload(fh, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        fh.seek(0)
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(fh.read())
        tmp.close()
        return tmp.name

    def load(self) -> List[Document]:
        docs: List[Document] = []
        for file_meta in self._list_files(self.folder_id):
            local_path = self._download_file(file_meta)
            try:
                docs.extend(load_file(local_path))
            finally:
                os.remove(local_path)
        return docs

def is_markdown(content: str) -> bool:
    md_indicators = ["#", "-", "*", "`", ">", "[", "!", "```"]
    lines = content.strip().splitlines()
    return any(line.strip().startswith(tuple(md_indicators)) for line in lines[:5])  # Check first few lines


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Load documents from a Google Drive folder")
    parser.add_argument("folder_id", help="ID of the Google Drive folder")
    parser.add_argument("--credentials", default="credentials.json", help="Path to OAuth 2.0 credentials JSON")
    parser.add_argument("--token", default="token.json", help="Path to token JSON")
    args = parser.parse_args()

    loader = GoogleDriveMasterLoader(args.folder_id, credentials_path=args.credentials, token_path=args.token)
    documents = loader.load()

    print(f"\n✅ Loaded {len(documents)} documents from Google Drive\n")

    # Show metadata + content preview
    # Create Markdown content
    markdown_lines = []

    for i, doc in enumerate(documents, start=1):
        markdown_lines.append(f"## 📄 Document {i}\n")
        
        # Add metadata
        markdown_lines.append(f"**Metadata:**\n```json\n{json.dumps(doc.metadata, indent=2)}\n```\n")
        
        # Add content preview
        markdown_lines.append(f"**Content Preview:**")
        content = doc.page_content.strip()
        
        if is_markdown(content):
            markdown_lines.append(content + "\n")  # Keep as is
        else:
            preview = content[:1000] + ("..." if len(content) > 1000 else "")
            markdown_lines.append(f"```\n{preview}\n```\n")

    # Write to output.md file
    markdown_path = Path("output_documents.md")
    markdown_path.write_text("\n".join(markdown_lines), encoding="utf-8")

print("📝 Output saved to output_documents.md")


if __name__ == "__main__":
    main()
