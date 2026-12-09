-- ADR 0013 witness fixture A1 (write): public effect whose condition writes a Lua flag and
-- makes the effect available. The write only happens while the harness has armed the fixture,
-- so it occurs inside the witness query, not during card creation.
local s,id=GetID()
function s.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_SINGLE)
	e:SetCode(EFFECT_PUBLIC)
	e:SetCondition(s.cond)
	c:RegisterEffect(e)
	PW_EFFECT_A = e
	PW_EFFECT_A_INIT = e:GetFieldID()
end
function s.cond(e)
	if PW_ARMED then
		PW_FLAG = 1
		return true
	end
	return false
end
