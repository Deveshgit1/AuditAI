-- AuditAI Supabase Authentication & User Profiles Schema
-- Run this script once in your Supabase Dashboard -> SQL Editor.

create extension if not exists "pgcrypto";

-- 1. User Profiles table linked 1:1 with Supabase Auth (auth.users)
--    Stores both Email/Password signups and Google Cloud OAuth logins.
create table if not exists public.user_profiles (
    id uuid primary key references auth.users(id) on delete cascade,
    email text not null unique,
    full_name text not null default '',
    company_name text not null default '',
    role text not null default 'auditor',
    auth_provider text not null default 'email',
    avatar_url text not null default '',
    last_login_at timestamptz,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create index if not exists idx_user_profiles_email on public.user_profiles (email);

-- 2. Enable Row-Level Security so users can manage only their own row
--    safely using the Supabase publishable key + verified user JWT.
alter table public.user_profiles enable row level security;

drop policy if exists "Users can view own profile" on public.user_profiles;
create policy "Users can view own profile"
    on public.user_profiles
    for select
    using (auth.uid() = id);

drop policy if exists "Users can insert own profile" on public.user_profiles;
create policy "Users can insert own profile"
    on public.user_profiles
    for insert
    with check (auth.uid() = id);

drop policy if exists "Users can update own profile" on public.user_profiles;
create policy "Users can update own profile"
    on public.user_profiles
    for update
    using (auth.uid() = id)
    with check (auth.uid() = id);

-- 3. Automatic updated_at trigger
create or replace function public.set_updated_at()
returns trigger
language plpgsql
as $$
begin
    new.updated_at = now();
    return new;
end;
$$;

drop trigger if exists trg_user_profiles_updated_at on public.user_profiles;
create trigger trg_user_profiles_updated_at
    before update on public.user_profiles
    for each row
    execute function public.set_updated_at();

-- 4. Automatic profile creation when a user registers via Email/Password OR Google OAuth
create or replace function public.handle_new_auth_user()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
declare
    meta jsonb := coalesce(new.raw_user_meta_data, '{}'::jsonb);
    app_meta jsonb := coalesce(new.raw_app_meta_data, '{}'::jsonb);
    resolved_name text := coalesce(
        nullif(trim(meta ->> 'full_name'), ''),
        nullif(trim(meta ->> 'name'), ''),
        split_part(coalesce(new.email, ''), '@', 1)
    );
    resolved_avatar text := coalesce(
        nullif(trim(meta ->> 'avatar_url'), ''),
        nullif(trim(meta ->> 'picture'), ''),
        ''
    );
    resolved_provider text := coalesce(
        nullif(trim(app_meta ->> 'provider'), ''),
        'email'
    );
    resolved_company text := coalesce(nullif(trim(meta ->> 'company_name'), ''), '');
begin
    insert into public.user_profiles (
        id, email, full_name, company_name, role, auth_provider, avatar_url, last_login_at
    )
    values (
        new.id,
        coalesce(new.email, ''),
        resolved_name,
        resolved_company,
        coalesce(nullif(trim(meta ->> 'role'), ''), 'auditor'),
        resolved_provider,
        resolved_avatar,
        now()
    )
    on conflict (id) do update set
        email = excluded.email,
        full_name = case when excluded.full_name <> '' then excluded.full_name else public.user_profiles.full_name end,
        avatar_url = case when excluded.avatar_url <> '' then excluded.avatar_url else public.user_profiles.avatar_url end,
        auth_provider = excluded.auth_provider,
        last_login_at = now();

    return new;
end;
$$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
    after insert on auth.users
    for each row
    execute function public.handle_new_auth_user();

-- Signed-in users need table privileges; Row-Level Security above still limits them to their own rows.
grant select, insert, update, delete on public.user_profiles to authenticated;
