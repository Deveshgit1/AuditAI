-- AuditAI Per-User Persistent Financial Vault Migration
-- Run this script once in your Supabase Dashboard -> SQL Editor.
-- Does not modify schema.sql (safe to run independently after schema.sql).

create table if not exists public.user_documents (
    id text not null,
    user_id uuid not null references auth.users(id) on delete cascade,
    filename text not null,
    file_format text not null default 'PDF',
    doc_type text not null default 'Other',
    record_json jsonb not null,
    raw_base64 text,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    primary key (user_id, id)
);

create index if not exists idx_user_documents_user_updated
    on public.user_documents (user_id, updated_at desc);

alter table public.user_documents enable row level security;

drop policy if exists "Users can view own vault documents" on public.user_documents;
create policy "Users can view own vault documents"
    on public.user_documents
    for select
    using (auth.uid() = user_id);

drop policy if exists "Users can insert own vault documents" on public.user_documents;
create policy "Users can insert own vault documents"
    on public.user_documents
    for insert
    with check (auth.uid() = user_id);

drop policy if exists "Users can update own vault documents" on public.user_documents;
create policy "Users can update own vault documents"
    on public.user_documents
    for update
    using (auth.uid() = user_id)
    with check (auth.uid() = user_id);

drop policy if exists "Users can delete own vault documents" on public.user_documents;
create policy "Users can delete own vault documents"
    on public.user_documents
    for delete
    using (auth.uid() = user_id);

create or replace function public.set_user_documents_updated_at()
returns trigger
language plpgsql
as $$
begin
    new.updated_at = now();
    return new;
end;
$$;

drop trigger if exists trg_user_documents_updated_at on public.user_documents;
create trigger trg_user_documents_updated_at
    before update on public.user_documents
    for each row
    execute function public.set_user_documents_updated_at();

-- Signed-in users need table privileges; Row-Level Security above still limits them to their own rows.
grant select, insert, update, delete on public.user_documents to authenticated;
